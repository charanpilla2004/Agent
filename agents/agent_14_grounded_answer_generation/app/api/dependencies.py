"""FastAPI Dependencies for Agent 14."""
from agents.agent_14_grounded_answer_generation.app.services.generation_service import (
    GroundedGenerationService,
)

_DEFAULT_SERVICE = GroundedGenerationService()


def get_generation_service() -> GroundedGenerationService:
    return _DEFAULT_SERVICE
