"""Liveness, Readiness, Pinned Model Registry & Metrics Routes for Agent 11."""
from fastapi import APIRouter, Response

from agents.agent_11_cross_encoder_reranking.app.api.routes import get_reranker_service
from agents.agent_11_cross_encoder_reranking.app.config.settings import settings
from agents.agent_11_cross_encoder_reranking.app.infrastructure.resource_monitor import ResourceMonitor
from agents.agent_11_cross_encoder_reranking.app.monitoring.metrics import metrics_recorder

router = APIRouter(prefix="/agent-11", tags=["Agent 11: Health & Registry"])


@router.get("/health", summary="Liveness check for Agent 11")
async def health_check() -> dict:
    svc = get_reranker_service()
    return {
        "status": "healthy",
        "agent": settings.AGENT_NAME,
        "service": settings.SERVICE_NAME,
        "version": settings.AGENT_VERSION,
        "enabled": settings.AGENT_11_ENABLED,
        "circuit_breaker_state": svc.circuit_breaker.state.value,
    }


@router.get("/ready", summary="Readiness check & loaded model state for Agent 11")
async def readiness_check() -> dict:
    svc = get_reranker_service()
    spec = svc.registry.get_spec(settings.DEFAULT_MODEL_ID)
    return {
        "ready": bool(settings.AGENT_11_ENABLED),
        "default_model_id": spec.model_id,
        "default_model_revision": spec.model_revision,
        "model_loaded_in_memory": svc.model_loader.is_loaded(spec.model_id, spec.model_revision),
        "circuit_breaker": svc.circuit_breaker.state.value,
        "resources": ResourceMonitor.capture().model_dump(),
        "metrics": metrics_recorder.snapshot(),
    }


@router.get("/models", summary="List approved pinned Cross-Encoder models")
async def list_pinned_models() -> dict:
    svc = get_reranker_service()
    return {
        "models": [m.model_dump() for m in svc.registry.list_specs()],
        "default_model_id": settings.DEFAULT_MODEL_ID,
    }


@router.get("/metrics", summary="Prometheus metrics endpoint for Agent 11")
async def prometheus_metrics() -> Response:
    return Response(
        content=metrics_recorder.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
