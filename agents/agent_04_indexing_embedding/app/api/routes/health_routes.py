"""Health and liveness probes for Agent 04 Vector Indexing & Hybrid Search."""
from fastapi import APIRouter

router = APIRouter(prefix="/health", tags=["Health & Diagnostics"])


@router.get("/live", summary="Liveness Probe")
async def live():
    return {"status": "alive", "service": "agent_04_indexing_embedding"}


@router.get("/ready", summary="Readiness Probe")
async def ready():
    return {"status": "ready", "service": "agent_04_indexing_embedding"}
