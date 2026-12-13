"""Standard Reciprocal Rank Fusion Strategy: RRF(d) = Sum[ 1 / (k + rank_r(d)) ]."""
from typing import Dict, List, Tuple

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import (
    AggregationPolicy,
    FusionRuntimeConfig,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_response import RetrieverContribution
from agents.agent_10_hybrid_retrieval_fusion.app.services.deduplication_service import MergedCandidateEntry
from agents.agent_10_hybrid_retrieval_fusion.app.strategies.base_fusion import BaseFusionStrategy


class RRFStrategy(BaseFusionStrategy):
    """Standard rank-based RRF using unweighted contributions across retrieval lists."""

    def score_candidate(
        self,
        entry: MergedCandidateEntry,
        *,
        config: FusionRuntimeConfig,
        exp_norm_scores: Dict[tuple[str, str, str], float],
        total_query_lists: int,
    ) -> Tuple[float, List[RetrieverContribution]]:
        k = config.rrf_k
        contributions: List[RetrieverContribution] = []
        raw_total = 0.0
        ckey = f"{entry.tenant_id}:{entry.document_id}:{entry.document_version}:{entry.chunk_id}"

        for occ in entry.occurrences:
            contrib = 1.0 / (k + occ.original_rank)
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
                    retriever_weight=1.0,
                    query_weight=1.0,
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
