"""Health check and Prometheus metrics endpoints."""
import json
from fastapi import APIRouter, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy import text

try:
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
except ImportError:
    CONTENT_TYPE_LATEST = "text/plain"
    generate_latest = lambda: b"# prometheus_client not installed\nrag_ingestion_status 1\n"

from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import (
    async_engine,
    sync_engine,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.object_storage import (
    get_storage_engine,
)

router = APIRouter(tags=["Health & Monitoring"])


@router.get("/health", summary="Liveness Probe")
async def health_check():
    """Returns 200 OK if service is alive."""
    return {"status": "healthy", "service": "agent_01_document_ingestion"}


@router.get("/ready", summary="Readiness Probe")
async def readiness_check():
    """Checks DB connection and storage accessibility."""
    checks = {}

    # 1. Check Database (supports both async engines and sync SQLite bridge)
    try:
        conn_ctx = async_engine.connect() if hasattr(async_engine, "connect") else sync_engine.connect()
        if hasattr(conn_ctx, "__aenter__"):
            async with conn_ctx as conn:
                await conn.execute(text("SELECT 1"))
        else:
            with conn_ctx as conn:
                conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as e:
        checks["database"] = f"error: {str(e)}"

    # 2. Check Storage
    try:
        get_storage_engine()
        checks["storage"] = "ok"
    except Exception as e:
        checks["storage"] = f"error: {str(e)}"

    is_ready = all(v == "ok" for v in checks.values())
    status_code = status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE

    return JSONResponse(
        content={"status": "ready" if is_ready else "not_ready", "checks": checks},
        status_code=status_code,
    )


@router.get("/metrics", summary="Prometheus Metrics")
async def prometheus_metrics():
    """Exposes Prometheus application metrics for scraping."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
