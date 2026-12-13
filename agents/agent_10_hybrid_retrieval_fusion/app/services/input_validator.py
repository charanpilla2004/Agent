"""Request Freshness, Execution Replay & Configuration Validator for Agent 10."""
from datetime import datetime, timezone
from typing import Optional

from agents.agent_10_hybrid_retrieval_fusion.app.config.settings import settings
from agents.agent_10_hybrid_retrieval_fusion.app.exceptions.fusion_exceptions import (
    FusionConfigurationError,
    FusionValidationError,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_request import HybridFusionRequest


class InputValidator:
    """Validates fusion configuration bounds, timestamps, and duplicate execution envelopes."""

    @staticmethod
    def validate_request(request: HybridFusionRequest) -> HybridFusionRequest:
        cfg = request.fusion_config
        if cfg.rrf_k < 1:
            raise FusionConfigurationError(f"Invalid RRF smoothing constant k={cfg.rrf_k}; must be >= 1.")
        if cfg.top_n < 1:
            raise FusionConfigurationError(f"Invalid top_n={cfg.top_n}; must be >= 1.")

        # Detect stale retrieval responses when UTC timestamp is supplied
        for env in (request.dense_execution, request.sparse_execution):
            if env and env.timestamp_utc:
                try:
                    ts_str = env.timestamp_utc.replace("Z", "+00:00")
                    dt = datetime.fromisoformat(ts_str)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    age_sec = (datetime.now(timezone.utc) - dt).total_seconds()
                    if age_sec > settings.MAX_STALE_SECONDS:
                        raise FusionValidationError(
                            f"Stale {env.retriever} retrieval execution '{env.execution_id}' (age={int(age_sec)}s > {settings.MAX_STALE_SECONDS}s)."
                        )
                except FusionValidationError:
                    raise
                except ValueError as exc:
                    raise FusionValidationError(f"Malformed timestamp_utc on {env.retriever}: {exc}") from exc

        # Detect conflicting identical execution IDs used across different retrievers
        if (
            request.dense_execution
            and request.sparse_execution
            and request.dense_execution.execution_id == request.sparse_execution.execution_id
        ):
            raise FusionValidationError(
                f"Duplicate retrieval_execution_id '{request.dense_execution.execution_id}' shared across dense and sparse."
            )

        return request
