"""API Transport Request & Health Schemas Re-Exporting Canonical Agent 14 Models."""
from typing import Any, Dict, List
from pydantic import BaseModel, ConfigDict

from agents.agent_14_grounded_answer_generation.app.models.request_models import Agent14GenerateRequest
from agents.agent_14_grounded_answer_generation.app.models.response_models import Agent14GenerateResponse


class Agent14HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: str
    service: str
    status: str
    agent_version: str
    schema_version: str
    metrics_snapshot: Dict[str, Any]


class Agent14ProvidersResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    providers: Dict[str, Any]
    prompt_versions: Dict[str, Any]


__all__ = [
    "Agent14GenerateRequest",
    "Agent14GenerateResponse",
    "Agent14HealthResponse",
    "Agent14ProvidersResponse",
]
