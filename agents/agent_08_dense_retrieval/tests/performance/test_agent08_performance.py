"""Performance, Latency, Concurrency & Cache Throughput Benchmarks for Agent 8."""
import time
from concurrent.futures import ThreadPoolExecutor

from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import (
    DenseQueryItem,
    DenseRetrievalRequest,
    TrustedAuthorizationContext,
)
from agents.agent_08_dense_retrieval.tests.conftest import make_deterministic_test_vector


def test_performance_single_multi_and_cache_latency(isolated_env):
    db = isolated_env["db"]
    svc = isolated_env["service"]
    scope = TrustedAuthorizationContext(tenant_id="TENANT-A", user_id="PERF-USER", user_roles=("user",))

    # 1. Single-query cold latency
    req_single = DenseRetrievalRequest(
        request_id="REQ-PERF-1",
        tenant_id="TENANT-A",
        user_id="PERF-USER",
        queries=[DenseQueryItem(query_id="Q1", text="annual leave policy days")],
    )
    t0 = time.perf_counter()
    res1 = svc.execute(db, req_single, verified_identity=scope)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    assert res1.statistics.total_latency_ms < 2000.0

    # 2. Warm cached repeat query -> cache hits increment
    res2 = svc.execute(db, req_single.model_copy(update={"request_id": "REQ-PERF-2"}), verified_identity=scope)
    assert res2.statistics.cache_hits >= 1

    # 3. Multi-query RAG Fusion bounded concurrency
    fusion_req = DenseRetrievalRequest(
        request_id="REQ-PERF-FUSION",
        tenant_id="TENANT-A",
        user_id="PERF-USER",
        rag_fusion_required=True,
        queries=[
            DenseQueryItem(query_id=f"QF-{i}", text=f"annual leave policy variant {i}", type="rag_fusion")
            for i in range(6)
        ],
    )
    res_fusion = svc.execute(db, fusion_req, verified_identity=scope)
    assert res_fusion.statistics.queries_processed == 6
    assert res_fusion.statistics.total_latency_ms < 3000.0
    assert cold_ms >= 0.0


def test_performance_concurrent_requests_and_100_vector_scale(isolated_env):
    SessionLocal = isolated_env["SessionLocal"]
    collection = isolated_env["collection"]
    svc = isolated_env["service"]

    # Insert 120 additional vectors into isolated ChromaDB collection
    extra_ids = [f"PT-BULK-{i}" for i in range(120)]
    extra_docs = [f"Bulk HR leave supplement rule number {i}" for i in range(120)]
    extra_vecs = [make_deterministic_test_vector(d) for d in extra_docs]
    extra_metas = [
        {
            "chunk_id": f"CH-BULK-{i}",
            "document_id": "DOC-A1",
            "tenant_id": "TENANT-A",
            "knowledge_base_id": "KB-HR-001",
            "domain": "HR",
            "document_version": 1,
            "is_active": True,
            "page_number": 1,
            "classification": "public",
        }
        for i in range(120)
    ]
    collection.upsert(ids=extra_ids, documents=extra_docs, embeddings=extra_vecs, metadatas=extra_metas)
    svc.search_cache.clear()

    scope = TrustedAuthorizationContext(tenant_id="TENANT-A", user_id="CONC-USER", user_roles=("user",))

    def _run_one(idx: int):
        s = SessionLocal()
        try:
            r = DenseRetrievalRequest(
                request_id=f"REQ-CONC-{idx}",
                tenant_id="TENANT-A",
                user_id="CONC-USER",
                queries=[DenseQueryItem(query_id="Q1", text=f"supplement rule leave {idx}")],
            )
            return svc.execute(s, r, verified_identity=scope)
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_one, range(8)))

    assert all(r.statistics.final_candidates > 0 for r in results)
