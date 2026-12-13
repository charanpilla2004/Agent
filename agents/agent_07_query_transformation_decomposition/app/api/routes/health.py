"""Health & Prometheus Metrics endpoints for Agent 7."""
import time
from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from agents.agent_07_query_transformation_decomposition.app.core.config import settings
from database.connection import SyncSessionLocal

router = APIRouter(prefix="/agent-7", tags=["Agent 07: Health & Metrics"])


@router.get("/health", summary="Agent 7 Health & Dependency Status")
async def agent7_health() -> dict:
    db_ok = False
    try:
        with SyncSessionLocal() as db:
            db.execute(text("SELECT 1"))
            db_ok = True
    except Exception:
        db_ok = False

    return {
        "status": "healthy" if settings.AGENT_7_ENABLED and db_ok else "degraded",
        "agent": settings.AGENT_NAME,
        "service": settings.SERVICE_NAME,
        "version": settings.AGENT_VERSION,
        "database_connected": db_ok,
        "embedding_model": settings.EMBEDDING_MODEL,
        "features": {
            "rewriting": settings.AGENT_7_ENABLE_QUERY_REWRITING,
            "expansion": settings.AGENT_7_ENABLE_QUERY_EXPANSION,
            "multi_query": settings.AGENT_7_ENABLE_MULTI_QUERY,
            "hyde": settings.AGENT_7_ENABLE_HYDE,
            "decomposition": settings.AGENT_7_ENABLE_DECOMPOSITION,
            "multi_hop": settings.AGENT_7_ENABLE_MULTI_HOP,
        },
        "timestamp": time.time(),
    }


@router.get("/metrics", summary="Prometheus Metrics for Agent 7")
async def agent7_metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
