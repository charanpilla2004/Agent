"""Scalability & Latency Performance Benchmarks for Agent 10 (100 / 1,000 / 10,000 Candidates)."""
import time

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import FusionRuntimeConfig
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_request import HybridFusionRequest
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import (
    RawRetrievalCandidate,
    RetrieverType,
)
from agents.agent_10_hybrid_retrieval_fusion.app.services.fusion_orchestrator import HybridFusionService


def _generate_candidates(n_per_retriever: int, overlap_ratio: float = 0.4):
    dense = []
    sparse = []
    overlap_n = int(n_per_retriever * overlap_ratio)
    for i in range(n_per_retriever):
        qid = f"Q{(i % 4) + 1}"
        cid_d = f"CH-{i}"
        dense.append(
            RawRetrievalCandidate(
                chunk_id=cid_d, document_id=f"DOC-{i // 10}", tenant_id="TENANT-PERF",
                query_id=qid, retriever=RetrieverType.DENSE, original_rank=i + 1,
                original_score=max(0.01, 1.0 - i / max(1, n_per_retriever)),
                retrieval_execution_id="ED", text=f"Dense text {i}",
            )
        )
        cid_s = f"CH-{i}" if i < overlap_n else f"CH-SP-{i}"
        sparse.append(
            RawRetrievalCandidate(
                chunk_id=cid_s, document_id=f"DOC-{i // 10}" if i < overlap_n else f"DOC-S-{i // 10}",
                tenant_id="TENANT-PERF", query_id=qid, retriever=RetrieverType.SPARSE,
                original_rank=i + 1, original_score=max(0.1, 30.0 - i * 0.001),
                retrieval_execution_id="ES", text=f"Sparse text {i}",
            )
        )
    return dense, sparse


def test_performance_fusion_100_1000_10000_candidates():
    svc = HybridFusionService()
    timings_ms = {}

    for total_target in (100, 1000, 10000):
        per_ret = total_target // 2
        dense, sparse = _generate_candidates(per_ret, overlap_ratio=0.3)
        req = HybridFusionRequest(
            request_id=f"REQ-PERF-{total_target}",
            tenant_id="TENANT-PERF",
            original_query="large scale fusion test",
            dense_results=dense,
            sparse_results=sparse,
            fusion_config=FusionRuntimeConfig(
                max_dense_results=min(per_ret, 2000),
                max_sparse_results=min(per_ret, 2000),
                max_candidates=min(total_target, 5000),
                top_n=30,
            ),
        )
        t0 = time.perf_counter()
        resp = svc.fuse(req, verified_tenant_id="TENANT-PERF", use_cache=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings_ms[total_target] = round(elapsed_ms, 2)
        assert len(resp.candidates) == 30

    assert timings_ms[100] < 500.0
    assert timings_ms[1000] < 1500.0
    assert timings_ms[10000] < 3000.0
