"""Standard RRF Service Wrapper."""
from typing import Dict

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import FusionAlgorithm, FusionRuntimeConfig
from agents.agent_10_hybrid_retrieval_fusion.app.services.deduplication_service import MergedCandidateEntry
from agents.agent_10_hybrid_retrieval_fusion.app.strategies.rrf_strategy import RRFStrategy


class RRFService:
    """Executes Standard Reciprocal Rank Fusion over deduplicated candidate entries."""

    def __init__(self) -> None:
        self.strategy = RRFStrategy()

    def score_all(
        self,
        registry: Dict[str, MergedCandidateEntry],
        *,
        config: FusionRuntimeConfig,
        exp_norm_scores: Dict[tuple[str, str, str], float],
        total_query_lists: int,
    ):
        eff_cfg = config.model_copy(update={"algorithm": FusionAlgorithm.RRF})
        return {
            ckey: self.strategy.score_candidate(
                entry,
                config=eff_cfg,
                exp_norm_scores=exp_norm_scores,
                total_query_lists=total_query_lists,
            )
            for ckey, entry in registry.items()
        }
