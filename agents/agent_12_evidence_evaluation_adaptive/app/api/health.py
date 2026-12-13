"""Health & Prometheus Metrics Endpoints for Agent 12."""
from fastapi import APIRouter, Response

from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings
from agents.agent_12_evidence_evaluation_adaptive.app.graph.workflow import HAS_LANGGRAPH
from agents.agent_12_evidence_evaluation_adaptive.app.monitoring.metrics import metrics_recorder

router = APIRouter(tags=["Agent 12: Health & Telemetry"])


@router.get("/agent-12/health", summary="Agent 12 Service & Policy Health Check")
async def agent12_health() -> dict:
    return {
        "agent_id": settings.AGENT_ID,
        "service": settings.SERVICE_NAME,
        "status": "HEALTHY" if settings.AGENT_12_ENABLED else "DISABLED",
        "schema_version": settings.SCHEMA_VERSION,
        "policy_version": settings.POLICY_VERSION,
        "langgraph_native": HAS_LANGGRAPH,
        "metrics_snapshot": metrics_recorder.snapshot(),
    }


@router.get("/agent-12/metrics", summary="Prometheus Metrics Scrape Endpoint for Agent 12")
async def agent12_metrics() -> Response:
    return Response(
        content=metrics_recorder.prometheus_payload(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
