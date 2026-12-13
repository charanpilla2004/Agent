"""Atomic Claim, Evidence Span, Sub-Check & Correction Schemas for Agent 15."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_15_claim_verification.app.models.enums import (
    CitationValidationStatus,
    ClaimType,
    ClaimVerdict,
    NliLabel,
    SeverityLevel,
)


class ExtractedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    original_sentence: str
    claim_text: str
    claim_type: ClaimType
    conditions: List[str] = Field(default_factory=list)
    qualifiers: List[str] = Field(default_factory=list)
    negations: List[str] = Field(default_factory=list)
    attached_citations: List[str] = Field(default_factory=list)
    answer_position: int = 0


class SpanReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    start: int
    end: int
    excerpt: str = ""
    alignment_score: float = 0.0
    nli_label: NliLabel = NliLabel.NEUTRAL


class NumericalVerificationDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    passed: bool = True
    reason: str = "ok"
    extracted_values: List[str] = Field(default_factory=list)
    derived_operation: Optional[str] = None
    derived_inputs: List[float] = Field(default_factory=list)
    derived_result: Optional[float] = None


class DateVerificationDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    passed: bool = True
    ambiguous_dates: List[str] = Field(default_factory=list)
    mismatched_dates: List[str] = Field(default_factory=list)
    reason: str = "ok"


class EntityVerificationDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    passed: bool = True
    verified_entities: List[str] = Field(default_factory=list)
    unverified_entities: List[str] = Field(default_factory=list)
    relationship_mismatch: bool = False
    reason: str = "ok"


class OmittedExceptionDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    exception_type: str
    condition_text: str
    severity: SeverityLevel
    reason: str


class ClaimVerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    original_sentence: str
    claim_text: str
    claim_type: ClaimType
    verdict: ClaimVerdict
    severity: SeverityLevel = SeverityLevel.MEDIUM
    confidence: float = 0.0
    reason: str = ""
    attached_citations: List[str] = Field(default_factory=list)
    supporting_spans: List[SpanReference] = Field(default_factory=list)
    contradictory_spans: List[SpanReference] = Field(default_factory=list)
    evidence_coverage: float = 0.0
    nli_verdict: NliLabel = NliLabel.NEUTRAL
    numerical_check: Optional[NumericalVerificationDetail] = None
    date_check: Optional[DateVerificationDetail] = None
    entity_check: Optional[EntityVerificationDetail] = None
    omitted_exceptions: List[OmittedExceptionDetail] = Field(default_factory=list)


class CitationValidationResultItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citation_id: str
    chunk_id: str
    document_id: Optional[str] = None
    status: CitationValidationStatus
    is_valid: bool = False
    supported_claim_ids: List[str] = Field(default_factory=list)
    mismatched_claim_ids: List[str] = Field(default_factory=list)
    details: str = ""


class ConflictPreservationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conflict_id: str
    topic: str
    document_ids: List[str] = Field(default_factory=list)
    conflicting_values: List[str] = Field(default_factory=list)
    resolved: bool = False
    resolution_criterion: Optional[str] = None
    winning_document_id: Optional[str] = None
    explanation: str = ""


class FailedClaimCorrectionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    original_claim: str
    problem: str
    correct_evidence: str
    supporting_chunk_ids: List[str] = Field(default_factory=list)
    required_action: str


class CorrectionRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    target_agent: str = "AGENT_14"
    correction_type: str = "CLAIM_CORRECTION"
    failed_claims: List[FailedClaimCorrectionItem] = Field(default_factory=list)
    preserve_supported_claims: bool = True
    attempt_number: int = 1
