"""Typed LangGraph-Compatible Verification Workflow State."""
from typing import Any, Callable, Dict, List, Optional, TypedDict
from sqlalchemy.orm import Session

from agents.agent_15_claim_verification.app.api.schemas.claim import (
    CitationValidationResultItem,
    ClaimVerificationResult,
    ConflictPreservationItem,
    CorrectionRequestPayload,
    ExtractedClaim,
    OmittedExceptionDetail,
)
from agents.agent_15_claim_verification.app.api.schemas.request import (
    Agent15VerifyRequest,
    EvidenceChunkInput,
)
from agents.agent_15_claim_verification.app.api.schemas.response import Agent15VerificationReport
from agents.agent_15_claim_verification.app.core.decision_engine import DecisionOutcome
from agents.agent_15_claim_verification.app.models.enums import CitationValidationStatus


class VerificationGraphState(TypedDict, total=False):
    request: Agent15VerifyRequest
    verified_tenant_id: str
    db_session: Optional[Session]
    regenerator: Optional[Callable[[Agent15VerifyRequest, Agent15VerificationReport], str]]
    trace_id: str
    attempt: int
    start_time: float

    # Intermediate artifacts
    evidence_by_chunk: Dict[str, EvidenceChunkInput]
    document_metadata_map: Dict[str, Dict[str, Any]]
    document_versions: Dict[str, int]
    evidence_hashes: List[str]
    security_events: List[str]
    claims: List[ExtractedClaim]
    citation_results: List[CitationValidationResultItem]
    citation_statuses: Dict[str, CitationValidationStatus]
    claim_targets: Dict[str, List[str]]
    claim_results: List[ClaimVerificationResult]
    conflicts: List[ConflictPreservationItem]
    exceptions: List[OmittedExceptionDetail]
    decision: DecisionOutcome
    correction_payload: Optional[CorrectionRequestPayload]
    report: Agent15VerificationReport

    stage_history: List[str]
    audit_trail: List[Dict[str, Any]]
    next_route: str
