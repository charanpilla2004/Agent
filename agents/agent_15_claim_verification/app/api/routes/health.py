"""Agent 15 FastAPI Health, Readiness & Prometheus Metrics Endpoints."""
from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from agents.agent_15_claim_verification.app.config import settings

health_router = APIRouter(tags=["Agent 15: Health"])
gateway_health_router = APIRouter(prefix="/verification", tags=["Agent 15: Health"])

_COUNTERS = {
    "agent15_requests_total": 0,
    "agent15_verified_total": 0,
    "agent15_needs_correction_total": 0,
    "agent15_blocked_total": 0,
}


def record_metric_event(overall_status: str) -> None:
    _COUNTERS["agent15_requests_total"] += 1
    if overall_status in {"VERIFIED", "VERIFIED_WITH_CAVEATS"}:
        _COUNTERS["agent15_verified_total"] += 1
    elif overall_status == "NEEDS_CORRECTION":
        _COUNTERS["agent15_needs_correction_total"] += 1
    elif overall_status == "BLOCKED":
        _COUNTERS["agent15_blocked_total"] += 1


def _health_payload():
    return {
        "status": "healthy",
        "agent_id": settings.AGENT_ID,
        "service_name": settings.SERVICE_NAME,
        "version": settings.VERIFICATION_VERSION,
    }


def _ready_payload():
    return {
        "status": "ready",
        "agent_id": settings.AGENT_ID,
        "nli_enabled": settings.ENABLE_NLI_VERIFICATION,
        "numerical_enabled": settings.ENABLE_NUMERICAL_VERIFICATION,
        "exception_detection_enabled": settings.ENABLE_EXCEPTION_DETECTION,
        "max_regeneration_attempts": settings.MAX_REGENERATION_ATTEMPTS,
    }


@health_router.get("/health")
async def health():
    return _health_payload()


@health_router.get("/ready")
async def ready():
    return _ready_payload()


@gateway_health_router.get("/health")
async def verification_health():
    return _health_payload()


@gateway_health_router.get("/ready")
async def verification_ready():
    return _ready_payload()


@gateway_health_router.get("/metrics", response_class=PlainTextResponse)
async def verification_metrics():
    lines = [
        f"# TYPE {k} counter\n{k} {v}"
        for k, v in _COUNTERS.items()
    ]
    return "\n".join(lines) + "\n"
