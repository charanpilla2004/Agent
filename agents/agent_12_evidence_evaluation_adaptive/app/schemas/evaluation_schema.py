"""Intermediate Evaluation Sub-Schemas for Agent 12 Modules (CRAG, Self-RAG, Contradictions, Authority, Freshness)."""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class RelevanceBand(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    IRRELEVANT = "IRRELEVANT"
    UNCERTAIN = "UNCERTAIN"


class CragLabel(str, Enum):
    CORRECT = "CORRECT"
    AMBIGUOUS = "AMBIGUOUS"
    INCORRECT = "INCORRECT"


class SelfRagRetrieveToken(str, Enum):
    RETRIEVE = "RETRIEVE"
    NO_RETRIEVE = "NO_RETRIEVE"


class SelfRagIsRelToken(str, Enum):
    RELEVANT = "RELEVANT"
    PARTIALLY_RELEVANT = "PARTIALLY_RELEVANT"
    IRRELEVANT = "IRRELEVANT"


class SelfRagIsSupToken(str, Enum):
    FULLY_SUPPORTED = "FULLY_SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    NO_SUPPORT = "NO_SUPPORT"
    CONTRADICTED = "CONTRADICTED"


class SelfRagIsUseToken(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class AuthorityTierLabel(str, Enum):
    HIGH_OFFICIAL = "HIGH_OFFICIAL"
    MEDIUM_POLICY = "MEDIUM_POLICY"
    LOW_INFORMAL = "LOW_INFORMAL"
    UNAPPROVED_DRAFT = "UNAPPROVED_DRAFT"
    UNKNOWN = "UNKNOWN"


class FreshnessStatus(str, Enum):
    CURRENT = "CURRENT"
    HISTORICAL_VALID = "HISTORICAL_VALID"
    STALE = "STALE"
    EXPIRED = "EXPIRED"
    FUTURE_EFFECTIVE = "FUTURE_EFFECTIVE"
    REVOKED = "REVOKED"
    SUPERSEDED = "SUPERSEDED"
    UNAPPROVED_DRAFT = "UNAPPROVED_DRAFT"
    UNKNOWN = "UNKNOWN"


class ContradictionSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    MODERATE = "MODERATE"
    MINOR = "MINOR"


class ContradictionResolutionStatus(str, Enum):
    RESOLVED_BY_HIERARCHY = "RESOLVED_BY_HIERARCHY"
    CONDITIONAL_COMPATIBLE = "CONDITIONAL_COMPATIBLE"
    UNRESOLVED_CONFLICT = "UNRESOLVED_CONFLICT"


class PreprocessedEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    parent_chunk_id: Optional[str] = None
    document_id: str
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    original_text: str
    normalized_text: str
    content_hash: str
    is_exact_duplicate: bool = False
    duplicate_of_chunk_id: Optional[str] = None
    is_valid: bool = True
    invalid_reason: Optional[str] = None
    missing_metadata_fields: List[str] = Field(default_factory=list)
    retrieval_score: Optional[float] = None
    fusion_score: Optional[float] = None
    reranking_score: Optional[float] = None
    retrieval_source: str = "hybrid"
    retrieval_sources: List[str] = Field(default_factory=list)
    query_ids: List[str] = Field(default_factory=list)
    subquestion_ids: List[str] = Field(default_factory=list)
    document_version: Optional[int] = None
    document_type: Optional[str] = None
    document_status: Optional[str] = None
    approval_status: Optional[str] = None
    authority_level: Optional[str] = None
    authority_tier: Optional[int] = None
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    page_number: Optional[int] = None
    jurisdiction: Optional[str] = None
    department: Optional[str] = None
    superseded_by: Optional[str] = None
    is_revoked: Optional[bool] = None
    is_draft: Optional[bool] = None
    external_source: bool = False
    section_metadata: Dict[str, Any] = Field(default_factory=dict)
    source_metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None


class ChunkRelevanceResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    relevance_band: RelevanceBand
    calibrated_score: float
    cross_encoder_score: Optional[float] = None
    semantic_similarity: Optional[float] = None
    llm_classification: Optional[RelevanceBand] = None
    lexical_overlap_score: float = 0.0
    supported_components: List[str] = Field(default_factory=list)
    unsupported_components: List[str] = Field(default_factory=list)
    explanation: str = ""
    evaluation_method: str = "hybrid_deterministic"
    prompt_injection_flagged: bool = False


class RelevanceEvaluationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    aggregate_relevance_score: float = 0.0
    max_chunk_score: float = 0.0
    high_count: int = 0
    medium_count: int = 0
    low_count: int = 0
    irrelevant_count: int = 0
    uncertain_count: int = 0
    chunk_results: List[ChunkRelevanceResult] = Field(default_factory=list)


class ComponentCoverageItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    component_id: str
    question_text: str
    criticality: str = "required"
    covered: bool = False
    coverage_strength: float = 0.0
    supporting_chunk_ids: List[str] = Field(default_factory=list)
    supporting_document_ids: List[str] = Field(default_factory=list)
    condition_satisfied: Optional[bool] = None


class CoverageEvaluationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_components: int = 0
    total_required_components: int = 0
    supported_required_components: int = 0
    unweighted_coverage: float = 0.0
    weighted_coverage: float = 0.0
    critical_components_missing: List[str] = Field(default_factory=list)
    missing_required_components: List[str] = Field(default_factory=list)
    missing_question_texts: List[str] = Field(default_factory=list)
    components: List[ComponentCoverageItem] = Field(default_factory=list)


class RedundancySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_count: int = 0
    unique_count: int = 0
    exact_duplicates_removed: int = 0
    semantic_near_duplicates_flagged: int = 0
    duplicate_ratio: float = 0.0
    duplicate_heavy: bool = False
    unique_document_count: int = 0
    unique_section_count: int = 0
    diversity_score: float = 0.0
    retained_chunk_ids: List[str] = Field(default_factory=list)
    dropped_duplicate_ids: List[str] = Field(default_factory=list)
    near_duplicate_clusters: List[List[str]] = Field(default_factory=list)


class ClaimTriple(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    subject: str
    predicate: str
    object_value: str
    normalized_numeric_value: Optional[float] = None
    unit_or_currency: Optional[str] = None
    polarity: str = "AFFIRMATIVE"  # AFFIRMATIVE | NEGATIVE
    condition_scope: Optional[str] = None
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None
    jurisdiction: Optional[str] = None
    department: Optional[str] = None


class ContradictionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contradiction_id: str
    chunk_id_a: str
    chunk_id_b: str
    document_id_a: str
    document_id_b: str
    topic_key: str
    claim_a_summary: str
    claim_b_summary: str
    severity: ContradictionSeverity
    resolution_status: ContradictionResolutionStatus
    winning_chunk_id: Optional[str] = None
    resolution_criterion: Optional[str] = None
    explanation: str


class ContradictionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_contradictions: int = 0
    critical_count: int = 0
    moderate_count: int = 0
    minor_count: int = 0
    unresolved_count: int = 0
    unresolved_critical_count: int = 0
    consistency_score: float = 1.0
    records: List[ContradictionRecord] = Field(default_factory=list)


class ChunkAuthorityAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    authority_label: AuthorityTierLabel
    authority_tier: int
    authority_score: float
    is_approved: Optional[bool] = None
    is_draft: bool = False
    authority_source: str = "unknown"
    reason: str = ""


class AuthorityEvaluationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    aggregate_authority_score: float = 0.0
    highest_authority_label: AuthorityTierLabel = AuthorityTierLabel.UNKNOWN
    has_unapproved_draft_only: bool = False
    unknown_authority_count: int = 0
    assessments: List[ChunkAuthorityAssessment] = Field(default_factory=list)


class ChunkFreshnessAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    freshness_status: FreshnessStatus
    freshness_score: float
    document_age_days: Optional[int] = None
    max_allowed_age_days: Optional[int] = None
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None
    superseded_by: Optional[str] = None
    reason: str = ""


class FreshnessEvaluationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    aggregate_freshness_score: float = 0.0
    historical_query_detected: bool = False
    expired_count: int = 0
    revoked_count: int = 0
    superseded_count: int = 0
    future_effective_count: int = 0
    stale_count: int = 0
    current_count: int = 0
    assessments: List[ChunkFreshnessAssessment] = Field(default_factory=list)


class SelfRagReflectionSignals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retrieve: SelfRagRetrieveToken
    is_rel: SelfRagIsRelToken
    is_sup: SelfRagIsSupToken
    is_use: SelfRagIsUseToken
    rationale: str = ""
