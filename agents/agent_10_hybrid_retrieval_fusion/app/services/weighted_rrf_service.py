"""Weighted RRF Service Wrapper."""
from typing import Dict

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import FusionRuntimeConfig
from agents.agent_10_hybrid_retrieval_fusion.app.services.deduplication_service import MergedCandidateEntry
from agents.agent_10_hybrid_retrieval_fusion.app.strategies.weighted_rrf_strategy import WeightedRRFStrategy


class WeightedRRFService:
    """Executes Weighted Reciprocal Rank Fusion honoring retriever & query weights."""

    def __init__(self) -> None:
        self.strategy = WeightedRRFStrategy()

    def score_all(
        self,
        registry: Dict[str, MergedCandidateEntry],
        *,
        config: FusionRuntimeConfig,
        exp_norm_scores: Dict[tuple[str, str, str], float],
        total_query_lists: int,
    ):
        return {
            ckey: self.strategy.score_candidate(
                entry,
                config=config,
                exp_norm_scores=exp_norm_scores,
                total_query_lists=total_query_lists,
            )
            for ckey, entry in registry.items()
        }
