"""Agent 15 FastAPI Verification Endpoints (Section 18)."""
from typing import List
from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_15_claim_verification.app.api.routes.health import record_metric_event
from agents.agent_15_claim_verification.app.api.schemas.claim import (
    CitationValidationResultItem,
    ClaimVerificationResult,
)
from agents.agent_15_claim_verification.app.api.schemas.request import Agent15VerifyRequest
from agents.agent_15_claim_verification.app.api.schemas.response import Agent15VerificationReport
from agents.agent_15_claim_verification.app.exceptions import Agent15Error
from agents.agent_15_claim_verification.app.graph.workflow import Agent15VerificationWorkflow
from agents.agent_15_claim_verification.app.repositories.citation_repository import VerificationRepository
from agents.agent_15_claim_verification.app.services.verification_service import ClaimVerificationService

router = APIRouter(prefix="/verification", tags=["Agent 15: Claim & Citation Verification"])

_DEFAULT_SERVICE = ClaimVerificationService()
_DEFAULT_WORKFLOW = Agent15VerificationWorkflow(service=_DEFAULT_SERVICE)


def _resolve_verified_payload(
    payload: Agent15VerifyRequest,
    identity: AuthenticatedIdentity,
) -> tuple[str, Agent15VerifyRequest]:
    if identity.role != "super_admin" and payload.tenant_id != identity.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Authenticated tenant_id does not match request tenant_id.",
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
    "/verify",
    response_model=Agent15VerificationReport,
    summary="Run Complete Claim, Citation, Numerical, Date, Exception & Conflict Verification",
)
async def verify_response(
    payload: Agent15VerifyRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
    traceparent: str | None = Header(default=None),
) -> Agent15VerificationReport:
    eff_tenant, eff_req = _resolve_verified_payload(payload, identity)
    eff_req = eff_req.model_copy(update={"trace_id": eff_req.trace_id or traceparent})
    try:
        report = _DEFAULT_WORKFLOW.run(
            request=eff_req,
            verified_tenant_id=eff_tenant,
            db_session=db,
        )
        record_metric_event(report.overall_status.value)
        return report
    except Agent15Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc


@router.post(
    "/claims",
    response_model=List[ClaimVerificationResult],
    summary="Extract & Verify Claims Against Approved Evidence",
)
async def verify_claims(
    payload: Agent15VerifyRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
) -> List[ClaimVerificationResult]:
    eff_tenant, eff_req = _resolve_verified_payload(payload, identity)
    try:
        return _DEFAULT_SERVICE.verify_claims_only(
            req=eff_req,
            verified_tenant_id=eff_tenant,
            db_session=db,
        )
    except Agent15Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc


@router.post(
    "/citations",
    response_model=List[CitationValidationResultItem],
    summary="Validate Citations & Source Provenance Metadata",
)
async def verify_citations(
    payload: Agent15VerifyRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
) -> List[CitationValidationResultItem]:
    eff_tenant, eff_req = _resolve_verified_payload(payload, identity)
    try:
        return _DEFAULT_SERVICE.verify_citations_only(
            req=eff_req,
            verified_tenant_id=eff_tenant,
            db_session=db,
        )
    except Agent15Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc


@router.get(
    "/{request_id}",
    response_model=Agent15VerificationReport,
    summary="Fetch Persisted Verification Report (Strictly Tenant-Scoped)",
)
async def get_verification_report(
    request_id: str,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
) -> Agent15VerificationReport:
    report = VerificationRepository.get_report_by_request_id(
        db_session=db,
        request_id=request_id,
        tenant_id=identity.tenant_id,
    )
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Verification report not found for authenticated tenant.",
        )
    return report
