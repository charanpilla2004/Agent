"""Retrieval Quality & Intent Preservation Evaluation Suite for Agent 7 Transformations."""
import math
from typing import Dict, List, Set

from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    Agent7TransformRequest,
    ClassificationMetadataInput,
    RetrievalPreferencesInput,
)
from agents.agent_07_query_transformation_decomposition.app.services.transformation_service import (
    TransformationService,
)
from agents.agent_07_query_transformation_decomposition.app.validators.semantic_validator import (
    text_similarity,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.core.rrf_ranker import (
    ReciprocalRankFusion,
)


CORPUS = [
    {"chunk_id": "C1", "document_id": "D1", "tenant_id": "T1", "text": "Paid time off annual leave entitlement allows permanent employees up to 20 vacation days and 10 sick accrual days."},
    {"chunk_id": "C2", "document_id": "D1", "tenant_id": "T1", "text": "Contract contingent workers receive prorated time off eligibility and leave carry-forward rules up to 5 days."},
    {"chunk_id": "C3", "document_id": "D2", "tenant_id": "T1", "text": "Information security cybersecurity controls require multi-factor authentication MFA and VPN for telework offsite work."},
    {"chunk_id": "C4", "document_id": "D3", "tenant_id": "T1", "text": "Expense claim travel reimbursement policy requires itemized receipts for corporate meals and lodging."},
]


def _rank_corpus(query_text: str, k: int = 3) -> List[Dict]:
    scored = sorted(
        [(text_similarity(query_text, doc["text"]), doc) for doc in CORPUS],
        key=lambda x: x[0],
        reverse=True,
    )
    return [{**doc, "relevance_score": s} for s, doc in scored[:k]]


def _recall_at_k(retrieved: List[Dict], relevant: Set[str], k: int = 2) -> float:
    got = {r["chunk_id"] for r in retrieved[:k]}
    return len(got & relevant) / len(relevant) if relevant else 0.0


def _mrr(retrieved: List[Dict], relevant: Set[str]) -> float:
    for idx, r in enumerate(retrieved, start=1):
        if r["chunk_id"] in relevant:
            return 1.0 / idx
    return 0.0


def _ndcg_at_k(retrieved: List[Dict], relevant: Set[str], k: int = 3) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(retrieved[:k]) if r["chunk_id"] in relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def test_retrieval_evaluation_across_transformation_strategies(deterministic_llm):
    svc = TransformationService(llm_service=deterministic_llm)

    # Query written with HR synonyms/terminology that benefit from expansion + HyDE + decomposition
    req = Agent7TransformRequest(
        request_id="REQ-EVAL-1",
        tenant_id="T1",
        user_id="U1",
        conversation_id="C1",
        original_query="Compare permanent and contract employee leave eligibility, annual limits, and carry-forward rules.",
        classification_metadata=ClassificationMetadataInput(
            intent="comparison",
            complexity="complex",
            decomposition_required=True,
            rag_fusion_required=True,
        ),
        retrieval_preferences=RetrievalPreferencesInput(mode="Hybrid", top_k=3, hyde_eligible=True),
    )
    plan = svc.transform(req)
    relevant_docs = {"C1", "C2"}

    # 1. Original-only baseline retrieval
    orig_res = _rank_corpus(plan.original_query, k=3)
    # 2. Expanded / Multi-query + Decomposed fused via RRF
    active_queries = [q.query_text for q in plan.queries if q.retrieval_enabled]
    ranked_lists = [_rank_corpus(qt, k=3) for qt in active_queries]
    if plan.hyde_passages:
        ranked_lists.append(_rank_corpus(plan.hyde_passages[0].hypothetical_text, k=3))

    fused_res = ReciprocalRankFusion.fuse(ranked_lists, k=60, top_k=3)

    recall_orig = _recall_at_k(orig_res, relevant_docs, k=2)
    recall_fused = _recall_at_k(fused_res, relevant_docs, k=2)
    mrr_fused = _mrr(fused_res, relevant_docs)
    ndcg_fused = _ndcg_at_k(fused_res, relevant_docs, k=3)

    # Intent preservation check across all validated queries
    validated_details = [q.validation_detail for q in plan.queries if q.validation_detail]
    assert all(vd.intent_preserved for vd in validated_details)
    assert recall_fused >= recall_orig
    assert recall_fused == 1.0
    assert mrr_fused == 1.0
    assert ndcg_fused >= 0.9
