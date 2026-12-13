"""Abstract Base Fusion Strategy Interface for Agent 10."""
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import FusionRuntimeConfig
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_response import RetrieverContribution
from agents.agent_10_hybrid_retrieval_fusion.app.services.deduplication_service import MergedCandidateEntry


class BaseFusionStrategy(ABC):
    """Strategy contract for rank-based hybrid fusion algorithms."""

    @abstractmethod
    def score_candidate(
        self,
        entry: MergedCandidateEntry,
        *,
        config: FusionRuntimeConfig,
        exp_norm_scores: Dict[tuple[str, str, str], float],
        total_query_lists: int,
    ) -> Tuple[float, List[RetrieverContribution]]:
        """Computes fusion score and per-source provenance contributions for a deduplicated candidate."""
