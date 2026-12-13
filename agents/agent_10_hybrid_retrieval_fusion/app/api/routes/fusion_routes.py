"""FastAPI Hybrid Fusion Endpoint for Agent 10."""
from fastapi import APIRouter, Depends, HTTPException, Header, status
from typing import Optional

from agents.agent_10_hybrid_retrieval_fusion.app.api.dependencies import (
    AuthenticatedIdentity,
    get_fusion_service,
    require_authenticated_identity,
)
from agents.agent_10_hybrid_retrieval_fusion.app.exceptions.fusion_exceptions import Agent10Error
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_request import HybridFusionRequest
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_response import HybridFusionResponse
from agents.agent_10_hybrid_retrieval_fusion.app.services.fusion_orchestrator import HybridFusionService

router = APIRouter(prefix="/agent-10", tags=["Agent 10: Hybrid Retrieval & Fusion"])


@router.post(
    "/fusion",
    response_model=HybridFusionResponse,
    summary="Fuse Dense & Sparse Candidate Lists via RRF / Weighted RRF",
)
async def execute_hybrid_fusion(
    payload: HybridFusionRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    service: HybridFusionService = Depends(get_fusion_service),
    traceparent: Optional[str] = Header(default=None),
) -> HybridFusionResponse:
    if identity.role != "super_admin" and payload.tenant_id != identity.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tenant identity mismatch against authenticated token.",
        )

    verified_tenant = identity.tenant_id if identity.role != "super_admin" else payload.tenant_id
    eff_ctx = payload.execution_context.model_copy(
        update={
            "user_id": identity.user_id,
            "user_roles": (identity.role,),
            "trace_id": payload.execution_context.trace_id or traceparent,
            "enforce_tenant_isolation": True,
        }
    )
    eff_req = payload.model_copy(
        update={
            "tenant_id": verified_tenant,
            "execution_context": eff_ctx,
        }
    )

    try:
        return service.fuse(eff_req, verified_tenant_id=verified_tenant)
    except Agent10Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc
