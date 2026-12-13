"""FastAPI Authentication & Service Dependencies for Agent 10."""
from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    require_authenticated_identity,
)
from agents.agent_10_hybrid_retrieval_fusion.app.services.fusion_orchestrator import HybridFusionService

_FUSION_SERVICE = HybridFusionService()


def get_fusion_service() -> HybridFusionService:
    return _FUSION_SERVICE


__all__ = ["AuthenticatedIdentity", "require_authenticated_identity", "get_fusion_service"]
