"""Canonical Agent 15 Comprehensive Verification Report Schema."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_15_claim_verification.app.api.schemas.claim import (
    CitationValidationResultItem,
    ClaimVerificationResult,
    ConflictPreservationItem,
    CorrectionRequestPayload,
    DateVerificationDetail,
    EntityVerificationDetail,
    NumericalVerificationDetail,
    OmittedExceptionDetail,
    SpanReference,
)
from agents.agent_15_claim_verification.app.models.enums import (
    OverallVerificationStatus,
    SeverityLevel,
    VerificationNextAction,
)


class Agent15VerificationReport(BaseModel):
    """Comprehensive Section 16 Verification Report Produced by Agent 15."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str = "agent_15_claim_verification"
    verification_version: str = "1.0.0"
    request_id: str
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    trace_id: str
    overall_status: OverallVerificationStatus
    next_action: VerificationNextAction
    confidence: float = 0.0
    severity: SeverityLevel = SeverityLevel.LOW
    regeneration_count: int = 0
    verified_answer: str = ""

    claim_results: List[ClaimVerificationResult] = Field(default_factory=list)
    citation_results: List[CitationValidationResultItem] = Field(default_factory=list)
    supporting_spans: List[SpanReference] = Field(default_factory=list)
    contradictory_spans: List[SpanReference] = Field(default_factory=list)
    numerical_results: List[NumericalVerificationDetail] = Field(default_factory=list)
    date_results: List[DateVerificationDetail] = Field(default_factory=list)
    entity_results: List[EntityVerificationDetail] = Field(default_factory=list)
    exception_results: List[OmittedExceptionDetail] = Field(default_factory=list)
    conflicts: List[ConflictPreservationItem] = Field(default_factory=list)

    correction_instructions: Optional[CorrectionRequestPayload] = None
    warnings: List[str] = Field(default_factory=list)
    security_events: List[str] = Field(default_factory=list)
    audit_trail: List[Dict[str, Any]] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)
