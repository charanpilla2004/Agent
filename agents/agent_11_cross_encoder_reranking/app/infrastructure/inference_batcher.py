"""Memory-Aware, Adaptive-OOM, Deadline-Bounded Batch Inference Engine."""
from dataclasses import dataclass, field
import threading
import time
from typing import Dict, List, Optional

from agents.agent_11_cross_encoder_reranking.app.exceptions import InferenceExecutionError
from agents.agent_11_cross_encoder_reranking.app.models.base_reranker import BaseReranker
from agents.agent_11_cross_encoder_reranking.app.services.query_pair_builder import QueryDocumentPair


@dataclass
class BatchInferenceResult:
    scores_by_chunk: Dict[str, float] = field(default_factory=dict)
    failed_chunk_ids: List[str] = field(default_factory=list)
    batch_count: int = 0
    errors: List[str] = field(default_factory=list)
    timed_out: bool = False


class InferenceBatcher:
    """Runs bounded-concurrency mini-batches with adaptive OOM batch-halving & strict deadline checks."""

    def __init__(self, concurrency_limit: int = 2):
        self._semaphore = threading.BoundedSemaphore(value=max(1, concurrency_limit))

    def execute_batches(
        self,
        *,
        reranker: BaseReranker,
        pairs: List[QueryDocumentPair],
        batch_size: int,
        timeout_seconds: float,
        allow_partial_batch_failure: bool = True,
    ) -> BatchInferenceResult:
        if not pairs:
            return BatchInferenceResult()

        deadline = time.monotonic() + max(0.1, timeout_seconds)
        result = BatchInferenceResult()

        acquired = self._semaphore.acquire(timeout=max(0.05, timeout_seconds * 0.5))
        if not acquired:
            raise InferenceExecutionError("Timed out waiting for inference concurrency slot.", timed_out=True)

        try:
            idx = 0
            cur_bs = max(1, batch_size)
            while idx < len(pairs):
                if time.monotonic() > deadline:
                    result.timed_out = True
                    remaining = [p.chunk_id for p in pairs[idx:]]
                    result.failed_chunk_ids.extend(remaining)
                    result.errors.append(f"Inference deadline exceeded with {len(remaining)} pairs unscored.")
                    if not result.scores_by_chunk:
                        raise InferenceExecutionError("Inference timed out before any batch completed.", timed_out=True)
                    break

                chunk_pairs = pairs[idx : idx + cur_bs]
                raw_tuples = [(p.query, p.document_text) for p in chunk_pairs]

                try:
                    batch_scores = reranker.predict_batch(raw_tuples)
                    result.batch_count += 1
                    for pair_obj, score_val in zip(chunk_pairs, batch_scores):
                        result.scores_by_chunk[pair_obj.chunk_id] = float(score_val)
                    idx += len(chunk_pairs)
                except InferenceExecutionError as exc:
                    msg_low = exc.message.lower()
                    # Adaptive OOM / CUDA recovery by halving batch size safely
                    if ("out of memory" in msg_low or "oom" in msg_low) and cur_bs > 1:
                        cur_bs = max(1, cur_bs // 2)
                        result.errors.append(f"OOM detected; reduced batch_size to {cur_bs} and retried.")
                        continue
                    if not allow_partial_batch_failure:
                        raise
                    result.batch_count += 1
                    result.failed_chunk_ids.extend([p.chunk_id for p in chunk_pairs])
                    result.errors.append(f"Batch [{idx}:{idx + len(chunk_pairs)}] failed: {exc.message}")
                    idx += len(chunk_pairs)
        finally:
            self._semaphore.release()

        return result
