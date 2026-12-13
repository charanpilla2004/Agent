"""FastAPI routes for Agent 7 Query Transformation & Decomposition."""
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_07_query_transformation_decomposition.app.core.exceptions import Agent7Error
from agents.agent_07_query_transformation_decomposition.app.repositories.query_history_repository import (
    QueryHistoryRepository,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    Agent7TransformRequest,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.output_schema import (
    Agent7RequestHistoryResponse,
    Agent7Response,
)
from agents.agent_07_query_transformation_decomposition.app.services.transformation_service import (
    TransformationService,
)

router = APIRouter(prefix="/agent-7", tags=["Agent 07: Query Transformation & Decomposition"])


@router.post("/transform", response_model=Agent7Response, summary="Transform & Decompose Query into Execution Plan")
async def transform_query(
    payload: Agent7TransformRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
) -> Agent7Response:
    """Validates identity & executes conditional query rewriting, expansion, HyDE, decomposition & multi-hop planning."""
    if identity.role != "super_admin" and (
        payload.tenant_id != identity.tenant_id or payload.user_id != identity.user_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tenant or user identity mismatch against authenticated token.",
        )

    eff_payload = payload.model_copy(
        update={
            "tenant_id": identity.tenant_id if identity.role != "super_admin" else payload.tenant_id,
            "user_id": identity.user_id if identity.role != "super_admin" else payload.user_id,
            "user_roles": [identity.role],
            "group_ids": list(identity.group_ids),
        }
    )

    try:
        svc = TransformationService(db_session=db)
        return svc.transform(
            eff_payload,
            verified_tenant_id=eff_payload.tenant_id,
            verified_user_id=eff_payload.user_id,
            verify_db_ownership=True,
        )
    except Agent7Error as exc:
        raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message})


@router.get(
    "/requests/{request_id}",
    response_model=Agent7RequestHistoryResponse,
    summary="Inspect Authorized Query Transformation Lineage",
)
async def get_transformation_request(
    request_id: str,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
) -> Agent7RequestHistoryResponse:
    repo = QueryHistoryRepository(db)
    record = repo.get_authorized_request_history(
        request_id=request_id,
        tenant_id=identity.tenant_id,
        user_id=identity.user_id,
        role=identity.role,
    )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Transformation request not found or unauthorized.",
        )
    return record
