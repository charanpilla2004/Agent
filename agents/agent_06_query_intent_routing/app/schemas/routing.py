"""Pydantic v2 complexity, registry, confidence, strategy, and routing decision schemas."""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class RetrievalStrategy(str, Enum):
    DIRECT_RETRIEVAL = "DIRECT_RETRIEVAL"
    QUERY_DECOMPOSITION = "QUERY_DECOMPOSITION"
    RAG_FUSION = "RAG_FUSION"
    DECOMPOSITION_WITH_RAG_FUSION = "DECOMPOSITION_WITH_RAG_FUSION"
    HYBRID_DENSE_SPARSE = "HYBRID_DENSE_SPARSE"
    MULTI_DOCUMENT_RETRIEVAL = "MULTI_DOCUMENT_RETRIEVAL"
    NO_DOCUMENT_RETRIEVAL = "NO_DOCUMENT_RETRIEVAL"


class ComplexityLevel(str, Enum):
    SIMPLE = "SIMPLE"
    MODERATE = "MODERATE"
    COMPLEX = "COMPLEX"
    ADVANCED = "ADVANCED"


class ConfidenceBand(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class RouteDecisionType(str, Enum):
    DOCUMENT_RETRIEVAL = "DOCUMENT_RETRIEVAL"
    STRUCTURED_DATA_EXECUTION = "STRUCTURED_DATA_EXECUTION"
    HYBRID_EXECUTION = "HYBRID_EXECUTION"
    GENERAL_CONVERSATION = "GENERAL_CONVERSATION"
    ASK_CLARIFICATION = "ASK_CLARIFICATION"
    SAFE_FALLBACK = "SAFE_FALLBACK"
    REJECT_UNAUTHORIZED = "REJECT_UNAUTHORIZED"
    TEMPORARY_SERVICE_UNAVAILABLE = "TEMPORARY_SERVICE_UNAVAILABLE"


class DecisionStatus(str, Enum):
    READY = "READY"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    FALLBACK = "FALLBACK"
    REJECTED = "REJECTED"
    UNAVAILABLE = "UNAVAILABLE"


class ComplexityResult(BaseModel):
    """Module 10 output: Deterministic weighted complexity assessment."""

    model_config = ConfigDict(extra="forbid")

    level: ComplexityLevel
    score: float = Field(..., ge=0.0, le=100.0)
    factor_breakdown: Dict[str, float] = Field(default_factory=dict)
    estimated_execution_steps: int = Field(default=1, ge=1)


class KnowledgeBaseCandidate(BaseModel):
    knowledge_base_id: str
    domain: str
    subdomain: Optional[str] = None
    vector_collection: str
    document_ids: List[str] = Field(default_factory=list)
    document_types: List[str] = Field(default_factory=list)
    active_document_count: int = 0
    match_score: float = Field(default=0.0, ge=0.0, le=1.0)


class KnowledgeBaseResolution(BaseModel):
    """Module 8 output: Authorized tenant knowledge base & active document version resolution."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    knowledge_base_ids: List[str] = Field(default_factory=list)
    authorized_document_ids: List[str] = Field(default_factory=list)
    vector_collections: List[str] = Field(default_factory=list)
    candidates: List[KnowledgeBaseCandidate] = Field(default_factory=list)
    has_indexed_documents: bool = False
    excluded_unauthorized_count: int = 0
    excluded_inactive_or_unindexed_count: int = 0
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    fallback_reason: Optional[str] = None


class ToolDefinition(BaseModel):
    """Configurable metadata for allowlisted SQL/API execution tools."""

    model_config = ConfigDict(extra="forbid")

    tool_id: str
    tool_name: str
    description: str
    tool_kind: str = "SQL"  # SQL | API
    supported_domains: List[str] = Field(default_factory=list)
    supported_operations: List[str] = Field(default_factory=list)
    required_permissions: List[str] = Field(default_factory=list)
    input_schema: Dict[str, Any] = Field(default_factory=dict)
    execution_service: str
    enabled_status: bool = True


class ToolCandidate(BaseModel):
    tool_id: str
    tool_name: str
    tool_kind: str
    execution_service: str
    authorized: bool
    schema_valid: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    extracted_arguments: Dict[str, Any] = Field(default_factory=dict)
    rejection_reason: Optional[str] = None


class ToolResolution(BaseModel):
    """Module 9 output: Allowlisted & permission-checked SQL/API tool selection."""

    model_config = ConfigDict(extra="forbid")

    eligible_tool_ids: List[str] = Field(default_factory=list)
    candidates: List[ToolCandidate] = Field(default_factory=list)
    rejected_unauthorized_tools: List[str] = Field(default_factory=list)
    fallback_reason: Optional[str] = None


class ConfidenceResult(BaseModel):
    """Module 14 confidence vector across independent pipeline stages."""

    model_config = ConfigDict(extra="forbid")

    intent: float = Field(..., ge=0.0, le=1.0)
    query_type: float = Field(..., ge=0.0, le=1.0)
    domain: float = Field(..., ge=0.0, le=1.0)
    decomposition: float = Field(default=1.0, ge=0.0, le=1.0)
    query_generation: float = Field(default=1.0, ge=0.0, le=1.0)
    knowledge_base_resolution: float = Field(default=1.0, ge=0.0, le=1.0)
    overall: float = Field(..., ge=0.0, le=1.0)
    band: ConfidenceBand


class ExecutionPlanSummary(BaseModel):
    """Executable downstream routing plan without executing retrieval/SQL/LLM answer."""

    model_config = ConfigDict(extra="forbid")

    route: RouteDecisionType
    knowledge_base_ids: List[str] = Field(default_factory=list)
    document_ids: List[str] = Field(default_factory=list)
    vector_collections: List[str] = Field(default_factory=list)
    tool_ids: List[str] = Field(default_factory=list)
    retrieval_capabilities: List[str] = Field(default_factory=lambda: ["dense", "sparse_bm25", "rrf"])
    enforce_document_acl: bool = True
    clarification_prompt: Optional[str] = None
    fallback_response: Optional[str] = None


class RoutingDecision(BaseModel):
    """Validated final decision envelope."""

    model_config = ConfigDict(extra="forbid")

    route: RouteDecisionType
    decision_status: DecisionStatus
    retrieval_strategy: RetrievalStrategy
    fallback_reason: Optional[str] = None
    execution_plan: ExecutionPlanSummary
    security_warnings: List[str] = Field(default_factory=list)
