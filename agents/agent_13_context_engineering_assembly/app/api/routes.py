"""Non-Blocking Async FastAPI Endpoints for Agent 13 Context Engineering & Assembly."""
import asyncio
from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_13_context_engineering_assembly.app.exceptions import Agent13Error
from agents.agent_13_context_engineering_assembly.app.repositories.context_repository import ContextRepository
from agents.agent_13_context_engineering_assembly.app.schemas.input_schema import Agent13AssembleRequest
from agents.agent_13_context_engineering_assembly.app.schemas.output_schema import (
    Agent13ContextPackage,
    ContextPackageStatus,
)
from agents.agent_13_context_engineering_assembly.app.services.context_assembly_service import ContextAssemblyService

router = APIRouter(prefix="/agent-13", tags=["Agent 13: Context Engineering & Assembly"])

_SERVICE = ContextAssemblyService()


def get_context_service() -> ContextAssemblyService:
    return _SERVICE


@router.post(
    "/context/assemble",
    response_model=Agent13ContextPackage,
    summary="Assemble Structured, Budgeted & Citation-Preserving Context Package for Agent 14",
)
async def assemble_context(
    payload: Agent13AssembleRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
    service: ContextAssemblyService = Depends(get_context_service),
    traceparent: Optional[str] = Header(default=None),
) -> Agent13ContextPackage:
    """Enforces authenticated tenant scope and runs Agent 13's 19-node workflow off the event loop."""
    if identity.role != "super_admin" and payload.tenant_id != identity.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated tenant_id does not match payload tenant_id.",
        )

    eff_tenant = identity.tenant_id if identity.role != "super_admin" else payload.tenant_id
    eff_req = payload.model_copy(
        update={
            "tenant_id": eff_tenant,
            "authenticated_user_id": payload.authenticated_user_id or identity.user_id,
            "trace_id": payload.trace_id or traceparent,
        }
    )

    try:
        return await asyncio.to_thread(
            service.assemble,
            eff_req,
            verified_tenant_id=eff_tenant,
            db_session=db,
        )
    except Agent13Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc


@router.post(
    "/context/validate",
    summary="Validate Context Package Readiness, Provenance, Budget & Tenant Scope",
)
async def validate_context_package(
    package: Agent13ContextPackage,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
) -> Dict[str, Any]:
    if identity.role != "super_admin" and package.tenant_id != identity.tenant_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-tenant validation denied.")
    is_ready = package.status in (ContextPackageStatus.READY_FOR_GENERATION, ContextPackageStatus.READY_WITH_WARNINGS)
    return {
        "context_id": package.context_id,
        "request_id": package.request_id,
        "tenant_id": package.tenant_id,
        "status": package.status.value,
        "ready_for_agent_14": is_ready and package.validation.tenant_validated and package.validation.budget_validated,
        "validation": package.validation.model_dump(),
        "warnings": package.warnings,
    }


@router.get(
    "/context/{context_id}",
    summary="Inspect Tenant-Scoped Assembled Context Metadata Record",
)
async def get_context_record(
    context_id: str,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
) -> Dict[str, Any]:
    row = await asyncio.to_thread(
        ContextRepository.get_by_context_id,
        tenant_id=identity.tenant_id,
        context_id=context_id,
        db_session=db,
    )
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Context package not found for tenant.")
    return {
        "context_id": row.context_id,
        "request_id": row.request_id,
        "tenant_id": row.tenant_id,
        "status": row.status,
        "generation_model": row.generation_model,
        "input_evidence_count": row.input_evidence_count,
        "expanded_evidence_count": row.expanded_evidence_count,
        "deduplicated_count": row.deduplicated_count,
        "final_evidence_count": row.final_evidence_count,
        "compressed_count": row.compressed_count,
        "total_tokens": row.total_tokens,
        "token_budget": row.token_budget,
        "evidence_provenance_ids": row.evidence_provenance_ids,
        "conflicts_metadata": row.conflicts_metadata,
        "validation_summary": row.validation_summary,
        "warnings": row.warnings,
        "duration_ms": row.duration_ms,
    }
