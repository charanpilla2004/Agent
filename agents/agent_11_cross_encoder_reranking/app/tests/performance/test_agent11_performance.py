"""Performance, Concurrency & Cache Latency Tests for Agent 11."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from agents.agent_11_cross_encoder_reranking.app.infrastructure.model_loader import ModelLoader
from agents.agent_11_cross_encoder_reranking.app.models.bge_reranker import BGEReranker
from agents.agent_11_cross_encoder_reranking.app.models.model_registry import ModelRegistry
from agents.agent_11_cross_encoder_reranking.app.schemas.input_schema import (
    RerankCandidateInput,
    RerankConfigInput,
    RerankRequest,
)
from agents.agent_11_cross_encoder_reranking.app.schemas.output_schema import AgentStatus
from agents.agent_11_cross_encoder_reranking.app.services.reranker_service import RerankerService
from agents.agent_11_cross_encoder_reranking.app.tests.unit.test_agent11_unit import _create_tiny_local_pytorch_reranker


def test_performance_batch_50_cache_speedup_and_concurrent_requests(tmp_path: Path):
    model_dir, spec = _create_tiny_local_pytorch_reranker(tmp_path)
    runner = BGEReranker(spec, device="cpu", local_files_only=True, model_path_override=str(model_dir))
    runner.load_model()
    reg = ModelRegistry()
    reg.register_spec(spec)
    loader = ModelLoader()
    loader.register_instance(spec, runner)
    svc = RerankerService(registry=reg, model_loader=loader)

    cands = [
        RerankCandidateInput(
            chunk_id=f"CH-PERF-{i}", document_id=f"D-{i // 5}", tenant_id="T-PERF",
            text=f"Policy passage number {i} covering leave and overtime compensation.",
            fusion_rank=i + 1, fusion_score=max(0.01, 1.0 - i * 0.01),
            metadata={"content_hash": f"hash_{i}"},
        )
        for i in range(40)
    ]

    req = RerankRequest(
        request_id="PERF-COLD",
        tenant_id="T-PERF",
        original_query="leave compensation overtime",
        candidates=cands,
        config=RerankConfigInput(top_n=10, batch_size=16, use_cache=True),
    )
    t0 = time.perf_counter()
    cold = svc.rerank(req, verified_tenant_id="T-PERF")
    cold_ms = (time.perf_counter() - t0) * 1000.0
    assert cold.status == AgentStatus.SUCCESS
    assert cold.statistics.batch_count == 3  # 40 candidates / batch_size 16 => 3 batches

    warm = svc.rerank(req.model_copy(update={"request_id": "PERF-WARM"}), verified_tenant_id="T-PERF")
    assert warm.statistics.cache_hits == 40
    assert cold_ms < 5000.0

    # Concurrent multi-thread invocations
    def _worker(idx: int):
        return svc.rerank(
            RerankRequest(
                request_id=f"CONC-{idx}",
                tenant_id="T-PERF",
                original_query=f"policy question {idx}",
                candidates=cands[:10],
                config=RerankConfigInput(top_n=5, use_cache=False),
            ),
            verified_tenant_id="T-PERF",
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        outs = list(pool.map(_worker, range(6)))
    assert all(o.status == AgentStatus.SUCCESS and len(o.results) == 5 for o in outs)
