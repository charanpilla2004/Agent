"""Intermediate Processing Sub-Schemas for Agent 13 Context Engineering Pipeline."""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class NearDuplicateClass(str, Enum):
    EXACT_DUPLICATE = "EXACT_DUPLICATE"
    NEAR_IDENTICAL = "NEAR_IDENTICAL"
    SIMILAR_BUT_DISTINCT = "SIMILAR_BUT_DISTINCT"
    CONTRADICTORY = "CONTRADICTORY"
    DIFFERENT_SCOPE = "DIFFERENT_SCOPE"
    DIFFERENT_VERSION = "DIFFERENT_VERSION"
    UNCERTAIN = "UNCERTAIN"


class PriorityClass(str, Enum):
    PRIMARY = "PRIMARY"
    SUPPORTING = "SUPPORTING"
    EXCEPTION = "EXCEPTION"
    DEFINITION = "DEFINITION"
    CONDITION = "CONDITION"
    CONFLICTING = "CONFLICTING"
    HISTORICAL = "HISTORICAL"
    SUPPLEMENTARY = "SUPPLEMENTARY"


class CitationProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citation_id: str
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    document_id: str
    document_version: Optional[int] = None
    chunk_id: str
    parent_chunk_id: Optional[str] = None
    source_filename: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    section_path: Optional[str] = None
    sentence_ids: List[str] = Field(default_factory=list)
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    source_hash: str
    retrieval_origin: str = "hybrid"
    expansion_origin: Optional[str] = None
    compression_method: str = "none"
    compression_ratio: float = 1.0
    citation_complete: bool = True
    missing_citation_fields: List[str] = Field(default_factory=list)


class ExceptionRelationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    exception_id: str
    relationship: str = "EXCEPTION_TO"  # EXCEPTION_TO | PRECONDITION_FOR | LIMITATION_ON | EXEMPTION_FOR
    condition: str
    cue_phrase: str
    source_chunk_ids: List[str] = Field(default_factory=list)


class ConflictGroupRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conflict_id: str
    topic_key: str
    evidence_ids: List[str] = Field(default_factory=list)
    document_ids: List[str] = Field(default_factory=list)
    document_versions: List[Optional[int]] = Field(default_factory=list)
    conflicting_values: List[str] = Field(default_factory=list)
    scope: Optional[str] = None
    effective_dates: List[Optional[str]] = Field(default_factory=list)
    resolution_status: str = "UNRESOLVED"  # UNRESOLVED | SCOPE_DISTINGUISHED | VERSION_DISTINGUISHED
    original_texts: List[str] = Field(default_factory=list)
    explanation: str = ""


class PropositionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposition_id: str
    original_sentence: str
    subject: str
    predicate: str
    object_value: str
    conditions: List[str] = Field(default_factory=list)
    scope: Optional[str] = None
    effective_date: Optional[str] = None
    source_chunk_id: str
    document_id: str
    document_version: Optional[int] = None
    page_number: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None


class RaptorContextSummaryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary_id: str
    document_id: str
    document_version: Optional[int] = None
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    level: str
    section_path: Optional[str] = None
    summary_text: str
    leaf_chunk_ids: List[str] = Field(default_factory=list)
    has_conflict_with_leaf: bool = False
    conflict_note: Optional[str] = None


class TokenBudgetBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generation_model: str
    tokenizer_backend: str
    model_context_window: int
    system_tokens: int
    query_tokens: int
    history_tokens: int
    instruction_tokens: int
    tool_tokens: int
    output_reserve: int
    safety_margin: int
    available_evidence_tokens: int
    total_candidate_tokens: int = 0
    allocated_evidence_tokens: int = 0
    overflow_detected: bool = False


class WorkingEvidence(BaseModel):
    """Internal pipeline evidence unit carrying provenance, expansions, priority, and compression info."""

    model_config = ConfigDict(extra="ignore")

    evidence_id: str
    chunk_id: str
    parent_chunk_id: Optional[str] = None
    document_id: str
    document_version: Optional[int] = None
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    source_filename: Optional[str] = None
    original_text: str
    assembled_text: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    section_path: Optional[str] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    chunk_index: Optional[int] = None
    retrieval_score: float = 0.0
    rerank_score: float = 0.0
    relevance_score: float = 0.0
    coverage_score: float = 0.0
    authority_label: Optional[str] = None
    authority_tier: Optional[int] = None
    effective_from: Optional[str] = None
    effective_until: Optional[str] = None
    jurisdiction: Optional[str] = None
    department: Optional[str] = None
    retrieval_origin: str = "hybrid"
    expansion_origin: Optional[str] = None  # None | parent_partial | parent_full | neighbor_prev | neighbor_next
    supported_components: List[str] = Field(default_factory=list)
    content_hash: str
    embedding: Optional[List[float]] = None

    # Derived annotations
    priority_class: PriorityClass = PriorityClass.SUPPORTING
    priority_score: float = 0.0
    is_protected: bool = False
    has_exception: bool = False
    has_conflict: bool = False
    exception_ids: List[str] = Field(default_factory=list)
    conflict_ids: List[str] = Field(default_factory=list)
    consolidated_citations: List[CitationProvenance] = Field(default_factory=list)
    token_count: int = 0
    compressed: bool = False
    compression_method: str = "none"
    compression_ratio: float = 1.0
    sentence_ids: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
