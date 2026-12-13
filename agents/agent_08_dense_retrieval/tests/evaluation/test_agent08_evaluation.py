"""Dense Retrieval Evaluation Suite computing Recall@K, Precision@K, MRR, NDCG & ANN vs Exact."""
import math
from typing import Dict, List, Set

from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import (
    DenseQueryItem,
    DenseRetrievalRequest,
    RetrievalPreferencesSchema,
    TrustedAuthorizationContext,
)
from agents.agent_08_dense_retrieval.app.core.constants import SearchMode


def _recall_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 1.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def _precision_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    return len(set(top) & relevant) / len(top)


def _mrr(retrieved: List[str], relevant: Set[str]) -> float:
    for idx, cid in enumerate(retrieved, start=1):
        if cid in relevant:
            return 1.0 / idx
    return 0.0


def _ndcg_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    dcg = sum((1.0 / math.log2(i + 1)) for i, cid in enumerate(retrieved[:k], start=1) if cid in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum((1.0 / math.log2(i + 1)) for i in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def test_evaluation_retrieval_metrics_and_ann_vs_exact(isolated_env):
    db = isolated_env["db"]
    svc = isolated_env["service"]
    scope = TrustedAuthorizationContext(tenant_id="TENANT-A", user_id="EVAL-USER", user_roles=("user",))

    eval_cases: List[Dict] = [
        {
            "query": "How many annual leave and sick leave days?",
            "relevant": {"CH-A1-1", "CH-A1-2"},
        },
        {
            "query": "What is our password rotation standard with MFA?",
            "relevant": {"CH-A3-V2"},
        },
        {
            "query": "Maternity leave paid weeks",
            "relevant": {"CH-A1-ORPHAN"},
        },
    ]

    recalls: List[float] = []
    precisions: List[float] = []
    mrrs: List[float] = []
    ndcgs: List[float] = []

    for idx, case in enumerate(eval_cases):
        req_ann = DenseRetrievalRequest(
            request_id=f"REQ-EVAL-ANN-{idx}",
            tenant_id="TENANT-A",
            user_id="EVAL-USER",
            queries=[DenseQueryItem(query_id="Q1", text=case["query"])],
            retrieval_preferences=RetrievalPreferencesSchema(top_k=5, search_mode=SearchMode.APPROXIMATE),
        )
        req_exact = req_ann.model_copy(
            update={
                "request_id": f"REQ-EVAL-EXACT-{idx}",
                "retrieval_preferences": RetrievalPreferencesSchema(top_k=5, search_mode=SearchMode.EXACT),
            }
        )

        res_ann = svc.execute(db, req_ann, verified_identity=scope)
        res_exact = svc.execute(db, req_exact, verified_identity=scope)

        cids_ann = [c.chunk_id for c in res_ann.results]
        cids_exact = [c.chunk_id for c in res_exact.results]

        assert cids_ann == cids_exact
        recalls.append(_recall_at_k(cids_ann, case["relevant"], 5))
        precisions.append(_precision_at_k(cids_ann, case["relevant"], 5))
        mrrs.append(_mrr(cids_ann, case["relevant"]))
        ndcgs.append(_ndcg_at_k(cids_ann, case["relevant"], 5))

    mean_recall = sum(recalls) / len(recalls)
    mean_mrr = sum(mrrs) / len(mrrs)
    mean_ndcg = sum(ndcgs) / len(ndcgs)

    assert mean_recall == 1.0
    assert mean_mrr >= 0.5
    assert mean_ndcg >= 0.7
    assert len(precisions) == len(eval_cases)
