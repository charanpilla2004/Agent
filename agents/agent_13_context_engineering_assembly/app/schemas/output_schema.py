"""Canonical Agent 13 Structured Context Package Contract Consumed by Agent 14."""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    CitationProvenance,
    ConflictGroupRecord,
    ExceptionRelationRecord,
    PriorityClass,
    PropositionRecord,
    RaptorContextSummaryRecord,
    TokenBudgetBreakdown,
)


class ContextPackageStatus(str, Enum):
    READY_FOR_GENERATION = "READY_FOR_GENERATION"
    READY_WITH_WARNINGS = "READY_WITH_WARNINGS"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONTEXT_OVERFLOW = "CONTEXT_OVERFLOW"
    SECURITY_REJECTED = "SECURITY_REJECTED"
    INVALID_INPUT = "INVALID_INPUT"
    PROCESSING_FAILED = "PROCESSING_FAILED"


class ContextEvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    chunk_id: str
    document_id: str
    tenant_id: str
    text: str
    original_text: str
    priority_class: PriorityClass
    priority_score: float
    token_count: int
    order_position: int
    is_protected: bool = False
    compressed: bool = False
    compression_method: str = "none"
    compression_ratio: float = 1.0
    supported_components: List[str] = Field(default_factory=list)
    exception_ids: List[str] = Field(default_factory=list)
    conflict_ids: List[str] = Field(default_factory=list)
    citations: List[CitationProvenance] = Field(default_factory=list)


class ContextStatistics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_evidence_count: int = 0
    expanded_evidence_count: int = 0
    parent_expansions_count: int = 0
    neighbor_expansions_count: int = 0
    deduplicated_count: int = 0
    near_duplicate_consolidated_count: int = 0
    final_evidence_count: int = 0
    compressed_count: int = 0
    compression_fallback_count: int = 0
    propositions_count: int = 0
    raptor_summaries_count: int = 0
    total_tokens: int = 0
    token_budget: int = 0
    budget_utilization_ratio: float = 0.0
    ordering_strategy_used: str = "lost_in_the_middle"
    latency_ms: float = 0.0
    node_timings_ms: Dict[str, float] = Field(default_factory=dict)


class ContextValidationFlags(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_validated: bool = False
    kb_scope_validated: bool = False
    provenance_validated: bool = False
    citation_validated: bool = False
    exception_preservation_validated: bool = False
    conflict_preservation_validated: bool = False
    budget_validated: bool = False


class Agent13ContextPackage(BaseModel):
    """Canonical Section 19 Structured Context Package delivered to Agent 14."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str = "agent_13_context_engineering_assembly"
    request_id: str
    context_id: str
    context_version: str = "1.0"
    tenant_id: str
    user_id: Optional[str] = None
    query: str
    transformed_queries: List[str] = Field(default_factory=list)
    status: ContextPackageStatus
    evidence: List[ContextEvidenceItem] = Field(default_factory=list)
    propositions: List[PropositionRecord] = Field(default_factory=list)
    exception_relationships: List[ExceptionRelationRecord] = Field(default_factory=list)
    raptor_summaries: List[RaptorContextSummaryRecord] = Field(default_factory=list)
    conflicts: List[ConflictGroupRecord] = Field(default_factory=list)
    question_coverage: Dict[str, Any] = Field(default_factory=dict)
    budget_breakdown: Optional[TokenBudgetBreakdown] = None
    context_statistics: ContextStatistics = Field(default_factory=ContextStatistics)
    validation: ContextValidationFlags = Field(default_factory=ContextValidationFlags)
    formatted_context_text: str = ""
    warnings: List[str] = Field(default_factory=list)
    audit_trail: List[Dict[str, Any]] = Field(default_factory=list)
    trace_id: str
