"""Health, Readiness & Prometheus Metrics Endpoints for Agent 13."""
from fastapi import APIRouter, Response
from sqlalchemy import text

from database.connection import SyncSessionLocal
from agents.agent_13_context_engineering_assembly.app.config.settings import settings
from agents.agent_13_context_engineering_assembly.app.graph.workflow import HAS_LANGGRAPH
from agents.agent_13_context_engineering_assembly.app.monitoring.metrics import metrics_recorder

router = APIRouter(tags=["Agent 13: Health & Readiness"])


@router.get("/agent-13/health", summary="Agent 13 Liveness Check")
async def agent13_health() -> dict:
    return {
        "agent_id": settings.AGENT_ID,
        "service": settings.SERVICE_NAME,
        "status": "HEALTHY" if settings.AGENT_13_ENABLED else "DISABLED",
        "schema_version": settings.SCHEMA_VERSION,
        "langgraph_native": HAS_LANGGRAPH,
        "metrics_snapshot": metrics_recorder.snapshot(),
    }


@router.get("/agent-13/ready", summary="Agent 13 Readiness Check (Verifies Relational DB Connectivity)")
async def agent13_ready() -> dict:
    db_ok = False
    db = SyncSessionLocal()
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    finally:
        db.close()
    return {
        "agent_id": settings.AGENT_ID,
        "ready": bool(settings.AGENT_13_ENABLED and db_ok),
        "database_connected": db_ok,
    }


@router.get("/agent-13/metrics", summary="Prometheus Metrics Scrape Endpoint for Agent 13")
async def agent13_metrics() -> Response:
    return Response(
        content=metrics_recorder.prometheus_payload(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
