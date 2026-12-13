"""Evaluation Ranking & Latency Metrics for Agent 11 Cross-Encoder Reranking."""
import math
from typing import Dict, List, Set


def recall_at_k(ranked_ids: List[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 1.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def precision_at_k(ranked_ids: List[str], relevant: Set[str], k: int) -> float:
    top = ranked_ids[:k]
    return (len(set(top) & relevant) / len(top)) if top else 0.0


def mrr_at_k(ranked_ids: List[str], relevant: Set[str], k: int) -> float:
    for idx, cid in enumerate(ranked_ids[:k], start=1):
        if cid in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_ids: List[str], relevant: Set[str], k: int) -> float:
    dcg = sum((1.0 / math.log2(i + 1)) for i, cid in enumerate(ranked_ids[:k], start=1) if cid in relevant)
    idcg = sum((1.0 / math.log2(i + 1)) for i in range(1, min(len(relevant), k) + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 3)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 3)


def evaluate_ranking_bundle(
    *,
    queries_results: List[Dict[str, object]],
    k: int = 5,
) -> Dict[str, float]:
    if not queries_results:
        return {"mrr": 0.0, "ndcg": 0.0, "precision": 0.0, "recall": 0.0}
    mrrs, ndcgs, precs, recs = [], [], [], []
    for row in queries_results:
        ranked = list(row["ranked_ids"])  # type: ignore[arg-type]
        rel = set(row["relevant_ids"])  # type: ignore[arg-type]
        mrrs.append(mrr_at_k(ranked, rel, k))
        ndcgs.append(ndcg_at_k(ranked, rel, k))
        precs.append(precision_at_k(ranked, rel, k))
        recs.append(recall_at_k(ranked, rel, k))
    n = len(queries_results)
    return {
        f"mrr@{k}": round(sum(mrrs) / n, 4),
        f"ndcg@{k}": round(sum(ndcgs) / n, 4),
        f"precision@{k}": round(sum(precs) / n, 4),
        f"recall@{k}": round(sum(recs) / n, 4),
    }
