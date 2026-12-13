"""Health check and Kubernetes readiness probes for Agent 02."""
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/health", tags=["Health & Probes"])


class HealthStatus(BaseModel):
    service: str = "agent_02_document_cleaning_enrichment"
    status: str = "healthy"
    version: str = "2.0.0"


@router.get("/live", response_model=HealthStatus, summary="Liveness Probe")
async def liveness():
    return HealthStatus(status="alive")


@router.get("/ready", response_model=HealthStatus, summary="Readiness Probe")
async def readiness():
    return HealthStatus(status="ready")

