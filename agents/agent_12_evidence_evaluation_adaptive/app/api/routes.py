"""Non-Blocking Async FastAPI Endpoints for Agent 12 Evidence Evaluation & Persistence Query."""
import asyncio
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_12_evidence_evaluation_adaptive.app.exceptions import Agent12Error
from agents.agent_12_evidence_evaluation_adaptive.app.repositories.evaluation_repository import EvaluationRepository
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import Agent12EvaluateRequest
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import Agent12EvaluateResponse
from agents.agent_12_evidence_evaluation_adaptive.app.services.evaluation_service import EvidenceEvaluationService

router = APIRouter(prefix="/agent-12", tags=["Agent 12: Evidence Evaluation & Adaptive Retrieval"])

_SERVICE = EvidenceEvaluationService()


def get_evaluation_service() -> EvidenceEvaluationService:
    return _SERVICE


@router.post(
    "/evaluate",
    response_model=Agent12EvaluateResponse,
    summary="Evaluate Retrieved Evidence, Sufficiency, Contradictions & Adaptive Next Action",
)
async def evaluate_evidence(
    payload: Agent12EvaluateRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    service: EvidenceEvaluationService = Depends(get_evaluation_service),
    traceparent: Optional[str] = Header(default=None),
) -> Agent12EvaluateResponse:
    """Authenticates tenant scope and executes Agent 12's LangGraph workflow without blocking the event loop."""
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
            service.evaluate,
            eff_req,
            verified_tenant_id=eff_tenant,
        )
    except Agent12Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc


@router.get(
    "/evaluations/{request_id}",
    summary="Inspect Tenant-Scoped Evidence Evaluation Records for a Request",
)
async def get_request_evaluations(
    request_id: str,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
) -> Dict[str, Any]:
    rows = await asyncio.to_thread(
        EvaluationRepository.get_by_request,
        tenant_id=identity.tenant_id,
        request_id=request_id,
        db_session=db,
    )
    items: List[Dict[str, Any]] = [
        {
            "evaluation_id": r.evaluation_id,
            "request_id": r.request_id,
            "tenant_id": r.tenant_id,
            "retrieval_round": r.retrieval_round,
            "checkpoint_id": r.checkpoint_id,
            "decision": r.decision,
            "crag_label": r.crag_label,
            "overall_sufficiency_score": r.overall_sufficiency_score,
            "relevance_score": r.relevance_score,
            "coverage_score": r.coverage_score,
            "authority_score": r.authority_score,
            "freshness_score": r.freshness_score,
            "diversity_score": r.diversity_score,
            "contradiction_count": r.contradiction_count,
            "unresolved_critical_contradictions": r.unresolved_critical_contradictions,
            "selected_evidence_ids": r.selected_evidence_ids,
            "hard_gates_triggered": r.hard_gates_triggered,
            "duration_ms": r.duration_ms,
        }
        for r in rows
    ]
    return {"request_id": request_id, "tenant_id": identity.tenant_id, "rounds": items}
