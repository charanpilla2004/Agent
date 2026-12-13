"""Centralized Model Registry with Pinned Revisions, Upgrade/Rollback & Arbitrary-Path Guardrails."""
from typing import Dict, List, Optional

from agents.agent_11_cross_encoder_reranking.app.config.reranker_config import (
    ModelDeploymentStatus,
    PINNED_RERANKER_MODELS,
    RerankerModelSpec,
)
from agents.agent_11_cross_encoder_reranking.app.config.settings import settings
from agents.agent_11_cross_encoder_reranking.app.exceptions import RerankSecurityError


class ModelRegistry:
    """Manages approved, pinned Cross-Encoder versions & prevents unapproved model path injection."""

    def __init__(self, initial_models: Optional[Dict[str, dict]] = None):
        raw = initial_models if initial_models is not None else PINNED_RERANKER_MODELS
        self._specs: Dict[str, RerankerModelSpec] = {
            mid: RerankerModelSpec(**cfg) for mid, cfg in raw.items()
        }
        self._active_default_id: str = settings.DEFAULT_MODEL_ID
        self._history: List[str] = [self._active_default_id]

    def get_spec(self, model_id: Optional[str] = None) -> RerankerModelSpec:
        target = (model_id or self._active_default_id).strip()
        if target not in self._specs:
            raise RerankSecurityError(
                f"Rejected unapproved or unpinned model_id '{target}'. Arbitrary model paths are forbidden."
            )
        spec = self._specs[target]
        if spec.status == ModelDeploymentStatus.INACTIVE:
            raise RerankSecurityError(f"Model '{target}' is INACTIVE.")
        return spec

    def list_specs(self) -> List[RerankerModelSpec]:
        return list(self._specs.values())

    def register_spec(self, spec: RerankerModelSpec) -> None:
        self._specs[spec.model_id] = spec

    def activate_model(self, model_id: str) -> RerankerModelSpec:
        spec = self.get_spec(model_id)
        self._active_default_id = spec.model_id
        self._history.append(spec.model_id)
        return spec

    def rollback(self) -> RerankerModelSpec:
        if len(self._history) >= 2:
            self._history.pop()
            self._active_default_id = self._history[-1]
        return self.get_spec(self._active_default_id)
