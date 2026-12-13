"""Fusion Strategy Factory for Agent 10."""
from agents.agent_10_hybrid_retrieval_fusion.app.exceptions.fusion_exceptions import FusionConfigurationError
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import FusionAlgorithm
from agents.agent_10_hybrid_retrieval_fusion.app.strategies.base_fusion import BaseFusionStrategy
from agents.agent_10_hybrid_retrieval_fusion.app.strategies.rrf_strategy import RRFStrategy
from agents.agent_10_hybrid_retrieval_fusion.app.strategies.weighted_rrf_strategy import WeightedRRFStrategy


class FusionStrategyFactory:
    @staticmethod
    def create(algorithm: FusionAlgorithm) -> BaseFusionStrategy:
        if algorithm == FusionAlgorithm.RRF:
            return RRFStrategy()
        if algorithm == FusionAlgorithm.WEIGHTED_RRF:
            return WeightedRRFStrategy()
        raise FusionConfigurationError(f"Unsupported fusion algorithm '{algorithm}'.")
