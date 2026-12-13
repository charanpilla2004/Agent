"""Async FastAPI Endpoints for Agent 14 Grounded Answer Generation & SSE Streaming."""
import asyncio
from typing import Any, AsyncIterator, Dict, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_14_grounded_answer_generation.app.api.dependencies import get_generation_service
from agents.agent_14_grounded_answer_generation.app.api.schemas import (
    Agent14GenerateRequest,
    Agent14GenerateResponse,
    Agent14HealthResponse,
    Agent14ProvidersResponse,
)
from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.exceptions import Agent14Error
from agents.agent_14_grounded_answer_generation.app.observability.metrics import metrics_recorder
from agents.agent_14_grounded_answer_generation.app.prompts.prompt_registry import prompt_registry
from agents.agent_14_grounded_answer_generation.app.services.generation_service import (
    GroundedGenerationService,
)
from agents.agent_14_grounded_answer_generation.app.services.persistence_service import (
    GenerationPersistenceService,
)

router = APIRouter(prefix="/agent14", tags=["Agent 14: Grounded Answer Generation"])


def _enforce_payload_tenant(payload: Agent14GenerateRequest, identity: AuthenticatedIdentity) -> tuple[str, Agent14GenerateRequest]:
    if identity.role != "super_admin" and payload.tenant_id != identity.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated tenant_id does not match payload tenant_id.",
        )
    eff_tenant = identity.tenant_id if identity.role != "super_admin" else payload.tenant_id
    eff_req = payload.model_copy(
        update={
            "tenant_id": eff_tenant,
            "user_id": payload.user_id or identity.user_id,
        }
    )
    return eff_tenant, eff_req


@router.post(
    "/generate",
    response_model=Agent14GenerateResponse,
    summary="Generate Validated, Claim-Cited Answer Exclusively from Agent 13 Context",
)
async def generate_answer(
    payload: Agent14GenerateRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
    service: GroundedGenerationService = Depends(get_generation_service),
    traceparent: Optional[str] = Header(default=None),
) -> Agent14GenerateResponse:
    eff_tenant, eff_req = _enforce_payload_tenant(payload, identity)
    eff_req = eff_req.model_copy(update={"trace_id": eff_req.trace_id or traceparent})

    try:
        return await service.generate(
            eff_req,
            verified_tenant_id=eff_tenant,
            db_session=db,
        )
    except Agent14Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc


@router.post(
    "/generate/stream",
    summary="Stream Grounded Answer Generation Events over SSE with Cancellation & Heartbeats",
)
async def stream_answer(
    payload: Agent14GenerateRequest,
    raw_request: Request,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    service: GroundedGenerationService = Depends(get_generation_service),
    traceparent: Optional[str] = Header(default=None),
) -> StreamingResponse:
    eff_tenant, eff_req = _enforce_payload_tenant(payload, identity)
    eff_req = eff_req.model_copy(update={"trace_id": eff_req.trace_id or traceparent})
    cancel_evt = asyncio.Event()

    async def _sse_event_generator() -> AsyncIterator[str]:
        async for chunk in service.generate_stream(
            eff_req,
            verified_tenant_id=eff_tenant,
            cancel_event=cancel_evt,
        ):
            if await raw_request.is_disconnected():
                cancel_evt.set()
                break
            yield chunk

    return StreamingResponse(
        _sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/requests/{request_id}",
    summary="Inspect Tenant-Scoped Generation Audit, Attempts & Validation Record",
)
async def get_generation_request(
    request_id: str,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
) -> Dict[str, Any]:
    rec = await asyncio.to_thread(
        GenerationPersistenceService.get_request_record,
        tenant_id=identity.tenant_id,
        request_id=request_id,
        db_session=db,
    )
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Generation request not found for tenant.")
    return rec


@router.get("/health", response_model=Agent14HealthResponse, summary="Agent 14 Liveness & Telemetry Check")
async def agent14_health() -> Agent14HealthResponse:
    return Agent14HealthResponse(
        agent_id=settings.AGENT_ID,
        service=settings.SERVICE_NAME,
        status="HEALTHY" if settings.AGENT_14_ENABLED else "DISABLED",
        agent_version=settings.AGENT_VERSION,
        schema_version=settings.SCHEMA_VERSION,
        metrics_snapshot=metrics_recorder.snapshot(),
    )


@router.get("/providers", response_model=Agent14ProvidersResponse, summary="List Configured LLM Providers & Prompt Versions")
async def agent14_providers(
    service: GroundedGenerationService = Depends(get_generation_service),
) -> Agent14ProvidersResponse:
    provs = await service.providers_health()
    return Agent14ProvidersResponse(
        providers=provs,
        prompt_versions=prompt_registry.list_versions(),
    )


@router.get("/metrics", summary="Prometheus Metrics Endpoint for Agent 14")
async def agent14_metrics() -> Response:
    return Response(
        content=metrics_recorder.prometheus_payload(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
