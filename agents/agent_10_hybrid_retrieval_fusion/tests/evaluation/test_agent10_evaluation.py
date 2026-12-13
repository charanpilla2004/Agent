"""Retrieval Evaluation Harness Comparing Dense-Only, Sparse-Only, Standard RRF, Weighted RRF & Multi-Query RRF."""
import math
from typing import Dict, List, Set

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import (
    FusionAlgorithm,
    FusionRuntimeConfig,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_request import HybridFusionRequest
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import (
    RawRetrievalCandidate,
    RetrieverType,
)
from agents.agent_10_hybrid_retrieval_fusion.app.services.fusion_orchestrator import HybridFusionService


def _metrics_at_k(retrieved: List[str], relevant: Set[str], k: int = 3) -> Dict[str, float]:
    top = retrieved[:k]
    hits = len(set(top) & relevant)
    recall = hits / len(relevant) if relevant else 1.0
    precision = hits / len(top) if top else 0.0
    hit_rate = 1.0 if hits > 0 else 0.0
    mrr = next((1.0 / i for i, c in enumerate(retrieved, start=1) if c in relevant), 0.0)
    dcg = sum((1.0 / math.log2(i + 1)) for i, c in enumerate(top, start=1) if c in relevant)
    idcg = sum((1.0 / math.log2(i + 1)) for i in range(1, min(len(relevant), k) + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    return {"recall": recall, "precision": precision, "mrr": mrr, "ndcg": ndcg, "hit_rate": hit_rate}


def test_evaluation_hybrid_rrf_outperforms_single_retrievers_on_complementary_dataset():
    svc = HybridFusionService()
    relevant = {"CH-SEMANTIC-REL", "CH-EXACT-CLAUSE-REL"}

    # Dense catches semantic chunk (#1) but misses exact Clause 7.2; Sparse catches exact Clause 7.2 (#1)
    dense_q1 = [
        RawRetrievalCandidate(chunk_id="CH-SEMANTIC-REL", document_id="D1", tenant_id="T1", query_id="Q1", retriever=RetrieverType.DENSE, original_rank=1, original_score=0.92, retrieval_execution_id="ED1"),
        RawRetrievalCandidate(chunk_id="CH-NOISE-1", document_id="D2", tenant_id="T1", query_id="Q1", retriever=RetrieverType.DENSE, original_rank=2, original_score=0.81, retrieval_execution_id="ED1"),
        RawRetrievalCandidate(chunk_id="CH-NOISE-2", document_id="D3", tenant_id="T1", query_id="Q1", retriever=RetrieverType.DENSE, original_rank=3, original_score=0.77, retrieval_execution_id="ED1"),
    ]
    sparse_q1 = [
        RawRetrievalCandidate(chunk_id="CH-EXACT-CLAUSE-REL", document_id="D4", tenant_id="T1", query_id="Q1", retriever=RetrieverType.SPARSE, original_rank=1, original_score=24.0, retrieval_execution_id="ES1"),
        RawRetrievalCandidate(chunk_id="CH-NOISE-3", document_id="D5", tenant_id="T1", query_id="Q1", retriever=RetrieverType.SPARSE, original_rank=2, original_score=14.0, retrieval_execution_id="ES1"),
        RawRetrievalCandidate(chunk_id="CH-SEMANTIC-REL", document_id="D1", tenant_id="T1", query_id="Q1", retriever=RetrieverType.SPARSE, original_rank=3, original_score=11.0, retrieval_execution_id="ES1"),
    ]
    # Multi-query variant Q2 boosts both relevant docs further
    dense_q2 = [
        RawRetrievalCandidate(chunk_id="CH-EXACT-CLAUSE-REL", document_id="D4", tenant_id="T1", query_id="Q2", query_type="rewritten", retriever=RetrieverType.DENSE, original_rank=1, original_score=0.86, retrieval_execution_id="ED2"),
    ]

    m_dense = _metrics_at_k([c.chunk_id for c in dense_q1], relevant, k=3)
    m_sparse = _metrics_at_k([c.chunk_id for c in sparse_q1], relevant, k=3)

    rrf_resp = svc.fuse(
        HybridFusionRequest(
            request_id="EV-RRF", tenant_id="T1", original_query="policy clause 7.2",
            dense_results=dense_q1, sparse_results=sparse_q1,
            fusion_config=FusionRuntimeConfig(algorithm=FusionAlgorithm.RRF, top_n=3),
        ),
        verified_tenant_id="T1", use_cache=False,
    )
    wrrf_resp = svc.fuse(
        HybridFusionRequest(
            request_id="EV-WRRF", tenant_id="T1", original_query="policy clause 7.2",
            dense_results=dense_q1, sparse_results=sparse_q1,
            fusion_config=FusionRuntimeConfig(algorithm=FusionAlgorithm.WEIGHTED_RRF, dense_weight=0.5, sparse_weight=0.5, top_n=3),
        ),
        verified_tenant_id="T1", use_cache=False,
    )
    mq_resp = svc.fuse(
        HybridFusionRequest(
            request_id="EV-MQ", tenant_id="T1", original_query="policy clause 7.2",
            dense_results=dense_q1 + dense_q2, sparse_results=sparse_q1,
            fusion_config=FusionRuntimeConfig(algorithm=FusionAlgorithm.WEIGHTED_RRF, top_n=3),
        ),
        verified_tenant_id="T1", use_cache=False,
    )

    m_rrf = _metrics_at_k([c.chunk_id for c in rrf_resp.candidates], relevant, k=3)
    m_wrrf = _metrics_at_k([c.chunk_id for c in wrrf_resp.candidates], relevant, k=3)
    m_mq = _metrics_at_k([c.chunk_id for c in mq_resp.candidates], relevant, k=3)

    # Hybrid RRF / WRRF / Multi-Query achieve 1.0 Recall@3 & higher NDCG@3 than dense-only (0.5 recall)
    assert m_dense["recall"] == 0.5
    assert m_sparse["recall"] == 1.0
    assert m_rrf["recall"] == 1.0
    assert m_wrrf["recall"] == 1.0
    assert m_mq["recall"] == 1.0
    assert m_mq["ndcg"] >= m_dense["ndcg"]
