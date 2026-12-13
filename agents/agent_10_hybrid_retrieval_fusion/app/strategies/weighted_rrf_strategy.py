"""Weighted Reciprocal Rank Fusion Strategy: WRRF(d) = Sum[ w_q * w_r / (k + rank(q, r, d)) ]."""
from typing import Dict, List, Tuple

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import (
    AggregationPolicy,
    FusionRuntimeConfig,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_response import RetrieverContribution
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import RetrieverType
from agents.agent_10_hybrid_retrieval_fusion.app.services.deduplication_service import MergedCandidateEntry
from agents.agent_10_hybrid_retrieval_fusion.app.strategies.base_fusion import BaseFusionStrategy


class WeightedRRFStrategy(BaseFusionStrategy):
    """Weighted multi-query & multi-retriever RRF with safe zero-weight fallback."""

    def score_candidate(
        self,
        entry: MergedCandidateEntry,
        *,
        config: FusionRuntimeConfig,
        exp_norm_scores: Dict[tuple[str, str, str], float],
        total_query_lists: int,
    ) -> Tuple[float, List[RetrieverContribution]]:
        k = config.rrf_k
        w_dense = config.dense_weight
        w_sparse = config.sparse_weight
        if w_dense == 0.0 and w_sparse == 0.0 and config.fallback_uniform_when_zero_weights:
            w_dense = 0.5
            w_sparse = 0.5

        contributions: List[RetrieverContribution] = []
        raw_total = 0.0
        ckey = f"{entry.tenant_id}:{entry.document_id}:{entry.document_version}:{entry.chunk_id}"

        for occ in entry.occurrences:
            w_ret = w_dense if occ.retriever == RetrieverType.DENSE else w_sparse
            if config.aggregation_policy == AggregationPolicy.SUM:
                w_q = 1.0
            else:
                type_w = config.query_type_weights.get(occ.query_type.lower(), 1.0)
                w_q = occ.query_weight if occ.query_weight != 1.0 else type_w

            contrib = (w_q * w_ret) / (k + occ.original_rank)
            raw_total += contrib
            norm_val = exp_norm_scores.get((occ.retriever.value, occ.query_id, ckey))
            contributions.append(
                RetrieverContribution(
                    retriever=occ.retriever.value,
                    query_id=occ.query_id,
                    subquestion_id=occ.subquestion_id,
                    query_type=occ.query_type,
                    retrieval_execution_id=occ.retrieval_execution_id,
                    original_rank=occ.original_rank,
                    original_score=occ.original_score,
                    score_type=occ.score_type,
                    normalized_experimental_score=norm_val,
                    retriever_weight=w_ret,
                    query_weight=w_q,
                    rrf_contribution=round(contrib, 10),
                    is_hyde_assisted=occ.is_hyde,
                )
            )

        if config.aggregation_policy == AggregationPolicy.AVERAGE and contributions:
            final_score = raw_total / len(contributions)
        elif config.normalize_by_query_count and total_query_lists > 0:
            final_score = raw_total / total_query_lists
        else:
            final_score = raw_total

        return round(final_score, 10), contributions
