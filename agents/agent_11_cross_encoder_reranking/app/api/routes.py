"""Non-Blocking Async FastAPI Reranking Endpoints for Agent 11."""
import asyncio
from typing import Optional
from fastapi import APIRouter, Depends, Header, HTTPException, status

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    require_authenticated_identity,
)
from agents.agent_11_cross_encoder_reranking.app.exceptions import Agent11Error
from agents.agent_11_cross_encoder_reranking.app.schemas.input_schema import RerankRequest
from agents.agent_11_cross_encoder_reranking.app.schemas.output_schema import RerankResponse
from agents.agent_11_cross_encoder_reranking.app.services.reranker_service import RerankerService

router = APIRouter(prefix="/agent-11", tags=["Agent 11: Cross-Encoder Reranking"])

_SERVICE = RerankerService()


def get_reranker_service() -> RerankerService:
    return _SERVICE


@router.post(
    "/rerank",
    response_model=RerankResponse,
    summary="Cross-Encoder Rerank Fused Retrieval Candidates (Async Threadpool Offloaded)",
)
async def rerank_candidates(
    payload: RerankRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    service: RerankerService = Depends(get_reranker_service),
    traceparent: Optional[str] = Header(default=None),
) -> RerankResponse:
    """Validates identity & runs PyTorch Cross-Encoder inference without blocking the FastAPI event loop."""
    if identity.role != "super_admin" and payload.tenant_id != identity.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated tenant_id does not match payload tenant_id.",
        )

    eff_tenant = identity.tenant_id if identity.role != "super_admin" else payload.tenant_id
    eff_req = payload.model_copy(
        update={
            "tenant_id": eff_tenant,
            "trace_id": payload.trace_id or traceparent,
        }
    )

    try:
        return await asyncio.to_thread(
            service.rerank,
            eff_req,
            verified_tenant_id=eff_tenant,
        )
    except Agent11Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc
