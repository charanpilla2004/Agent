"""Claim-Level Extraction, Entailment, Contradiction & Validation Schemas."""
from enum import Enum
from typing import Any, Dict, List
from pydantic import BaseModel, ConfigDict, Field


class ClaimGroundingStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    NUMERICAL_MISMATCH = "NUMERICAL_MISMATCH"
    TEMPORAL_MISMATCH = "TEMPORAL_MISMATCH"
    PENDING_VALIDATION = "PENDING_VALIDATION"


class GeneratedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    text: str
    citations: List[str] = Field(default_factory=list)
    grounding_status: ClaimGroundingStatus = ClaimGroundingStatus.PENDING_VALIDATION
    entailment_score: float = 0.0
    matched_evidence_ids: List[str] = Field(default_factory=list)
    subquestion_id: str | None = None
    notes: str = ""


class ValidationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    grounding_passed: bool = False
    citations_passed: bool = False
    numerical_passed: bool = True
    temporal_passed: bool = True
    consistency_passed: bool = True
    safety_passed: bool = True
    retrieval_confidence: float = 0.0
    evidence_coverage_score: float = 0.0
    grounding_score: float = 0.0
    citation_coverage_ratio: float = 0.0
    unsupported_claims: List[str] = Field(default_factory=list)
    numerical_mismatches: List[str] = Field(default_factory=list)
    temporal_issues: List[str] = Field(default_factory=list)
    consistency_issues: List[str] = Field(default_factory=list)
    safety_violations: List[str] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)
