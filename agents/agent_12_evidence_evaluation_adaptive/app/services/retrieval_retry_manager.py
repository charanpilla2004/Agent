"""Section 15: Retry, Budget & Infinite-Loop Prevention Manager."""
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Set

from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import Agent12EvaluateRequest


@dataclass
class RetryGuardDecision:
    retries_exhausted: bool
    stop_reason: str | None
    repeated_chunk_ratio: float
    previous_query_hashes: Set[str]
    backoff_seconds: float
    is_permanent_failure: bool = False


def hash_query_text(text: str) -> str:
    return hashlib.sha256((text or "").strip().lower().encode("utf-8")).hexdigest()[:16]


class RetrievalRetryManager:
    """Enforces strict loop bounds, progress checks, repeated-chunk ratio limits, and backoff calculation."""

    _PERMANENT_ERRORS = {
        "TENANT_SECURITY_BLOCK",
        "AUTHORIZATION_DENIED",
        "INVALID_TENANT",
        "EMPTY_QUERY",
    }

    @staticmethod
    def evaluate_guards(request: Agent12EvaluateRequest) -> RetryGuardDecision:
        constraints = request.execution_constraints
        current_round = request.retrieval_round
        history = list(request.retrieval_history or [])

        prev_chunk_ids: Set[str] = set()
        prev_query_hashes: Set[str] = set()
        total_candidates_seen = len(request.retrieved_evidence)

        for h in history:
            prev_chunk_ids.update(h.chunk_ids)
            prev_query_hashes.update(h.query_hashes)
            total_candidates_seen += len(h.chunk_ids)
            if h.error_type and h.error_type.upper() in RetrievalRetryManager._PERMANENT_ERRORS:
                return RetryGuardDecision(
                    retries_exhausted=True,
                    stop_reason=f"Permanent error prevents retry: {h.error_type}",
                    repeated_chunk_ratio=0.0,
                    previous_query_hashes=prev_query_hashes,
                    backoff_seconds=0.0,
                    is_permanent_failure=True,
                )

        curr_chunk_ids = [e.chunk_id for e in request.retrieved_evidence]
        repeated_ratio = 0.0
        if curr_chunk_ids and prev_chunk_ids:
            overlap = sum(1 for cid in curr_chunk_ids if cid in prev_chunk_ids)
            repeated_ratio = round(overlap / len(curr_chunk_ids), 4)

        backoff = round(settings.RETRY_BASE_BACKOFF_SECONDS * (2 ** max(0, current_round - 1)), 4)

        # 1. Max retrieval rounds check
        if current_round >= constraints.max_retrieval_rounds:
            return RetryGuardDecision(
                retries_exhausted=True,
                stop_reason=f"Max retrieval rounds reached ({current_round}/{constraints.max_retrieval_rounds})",
                repeated_chunk_ratio=repeated_ratio,
                previous_query_hashes=prev_query_hashes,
                backoff_seconds=0.0,
            )

        # 2. Max latency budget check
        if (request.elapsed_ms_so_far / 1000.0) >= constraints.max_latency_seconds:
            return RetryGuardDecision(
                retries_exhausted=True,
                stop_reason=f"Latency budget exceeded ({request.elapsed_ms_so_far:.0f}ms >= {constraints.max_latency_seconds}s)",
                repeated_chunk_ratio=repeated_ratio,
                previous_query_hashes=prev_query_hashes,
                backoff_seconds=0.0,
            )

        # 3. Max total candidates check
        if total_candidates_seen >= constraints.max_total_candidates:
            return RetryGuardDecision(
                retries_exhausted=True,
                stop_reason=f"Max total candidate budget reached ({total_candidates_seen}/{constraints.max_total_candidates})",
                repeated_chunk_ratio=repeated_ratio,
                previous_query_hashes=prev_query_hashes,
                backoff_seconds=0.0,
            )

        # 4. Repeated chunks stagnation check (>= 80% overlap with earlier rounds)
        if history and repeated_ratio >= constraints.max_repeated_chunk_ratio:
            return RetryGuardDecision(
                retries_exhausted=True,
                stop_reason=(
                    f"Repeated-chunk stagnation ({repeated_ratio:.2f} >= {constraints.max_repeated_chunk_ratio:.2f})"
                ),
                repeated_chunk_ratio=repeated_ratio,
                previous_query_hashes=prev_query_hashes,
                backoff_seconds=0.0,
            )

        # 5. Insufficient progress between last two rounds
        if len(history) >= 2:
            prev2 = history[-2]
            prev1 = history[-1]
            cov_delta = prev1.coverage_score - prev2.coverage_score
            rel_delta = prev1.relevance_score - prev2.relevance_score
            if cov_delta < settings.MIN_COVERAGE_GAIN_DELTA and rel_delta < settings.MIN_RELEVANCE_GAIN_DELTA:
                return RetryGuardDecision(
                    retries_exhausted=True,
                    stop_reason="No material coverage or relevance improvement across consecutive rounds",
                    repeated_chunk_ratio=repeated_ratio,
                    previous_query_hashes=prev_query_hashes,
                    backoff_seconds=0.0,
                )

        return RetryGuardDecision(
            retries_exhausted=False,
            stop_reason=None,
            repeated_chunk_ratio=repeated_ratio,
            previous_query_hashes=prev_query_hashes,
            backoff_seconds=backoff,
        )
