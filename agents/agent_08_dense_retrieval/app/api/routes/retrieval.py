"""FastAPI Endpoints for Agent 8 Dense Retrieval."""
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Header, status
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import (
    DenseRetrievalRequest,
    TrustedAuthorizationContext,
)
from agents.agent_08_dense_retrieval.app.api.schemas.response_schema import DenseRetrievalResponse
from agents.agent_08_dense_retrieval.app.core.exceptions import Agent8Error
from agents.agent_08_dense_retrieval.app.services.dense_search_service import DenseRetrievalService

router = APIRouter(prefix="/agents/agent-08", tags=["Agent 08: Dense Retrieval"])

_DEFAULT_SERVICE = DenseRetrievalService()


@router.post(
    "/retrieve",
    response_model=DenseRetrievalResponse,
    summary="Execute Secure Multi-Tenant Dense Vector Retrieval",
)
async def retrieve_dense(
    payload: DenseRetrievalRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
    traceparent: Optional[str] = Header(default=None),
) -> DenseRetrievalResponse:
    """Enforces server-verified identity & executes multi-query dense retrieval."""
    if identity.role != "super_admin" and (
        payload.tenant_id != identity.tenant_id or payload.user_id != identity.user_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated identity does not match payload tenant_id or user_id.",
        )

    eff_tenant = identity.tenant_id if identity.role != "super_admin" else payload.tenant_id
    eff_user = identity.user_id if identity.role != "super_admin" else payload.user_id
    verified_scope = TrustedAuthorizationContext(
        tenant_id=eff_tenant,
        user_id=eff_user,
        user_roles=(identity.role,),
        group_ids=tuple(identity.group_ids),
        allowed_classifications=("public", "internal")
        if identity.role in {"user", "employee", "viewer", "editor"}
        else ("public", "internal", "confidential", "restricted"),
        enforce_document_acl=True,
    )

    eff_trace = payload.trace_id or traceparent
    eff_payload = payload.model_copy(
        update={
            "tenant_id": eff_tenant,
            "user_id": eff_user,
            "trace_id": eff_trace,
        }
    )

    try:
        return _DEFAULT_SERVICE.execute(
            db, eff_payload, verified_identity=verified_scope
        )
    except Agent8Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc
