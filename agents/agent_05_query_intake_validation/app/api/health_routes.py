"""Health, readiness, and Prometheus metrics endpoints for Agent 05."""
from fastapi import APIRouter, Response, status
from sqlalchemy import text

from database.connection import sync_engine
from agents.agent_05_query_intake_validation.app.core.config import settings
from agents.agent_05_query_intake_validation.app.services.rate_limit_service import (
    RedisSlidingWindowBackend,
)

try:
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
except ImportError:
    CONTENT_TYPE_LATEST = "text/plain"
    generate_latest = lambda: b"# prometheus_client not installed\n"

router = APIRouter(prefix="/agent5", tags=["Agent 05: Health & Monitoring"])


@router.get("/health/live", summary="Agent 05 Liveness Probe")
async def liveness():
    """Returns 200 OK while Agent 05 service is alive."""
    return {
        "status": "healthy",
        "service": settings.SERVICE_NAME,
        "version": settings.AGENT_VERSION,
    }


@router.get("/health/ready", summary="Agent 05 Readiness Probe")
async def readiness():
    """Checks relational database and optional Redis availability."""
    checks: dict[str, str] = {}
    try:
        with sync_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {type(exc).__name__}"

    if settings.REDIS_URL:
        backend = RedisSlidingWindowBackend(
            redis_url=settings.REDIS_URL,
            timeout_seconds=settings.REDIS_SOCKET_TIMEOUT_SECONDS,
            ssl_ca_certs=settings.REDIS_SSL_CA_CERTS,
        )
        try:
            ok = await backend.ping()
            checks["redis"] = "ok" if ok else "unreachable"
        except Exception as exc:
            checks["redis"] = f"error: {type(exc).__name__}"
        finally:
            await backend.close()
    else:
        checks["redis"] = "not_configured_local_fallback"

    db_ok = checks.get("database") == "ok"
    redis_ok = checks.get("redis") in {"ok", "not_configured_local_fallback"} or settings.RATE_LIMIT_FAIL_OPEN
    is_ready = db_ok and redis_ok

    return Response(
        content=str({"status": "ready" if is_ready else "not_ready", "checks": checks}).replace("'", '"'),
        status_code=status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        media_type="application/json",
    )


@router.get("/metrics", summary="Agent 05 Prometheus Metrics")
async def metrics():
    """Exposes Prometheus metrics for Agent 05."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
