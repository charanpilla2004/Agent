"""Canonical Agent 13 Input Contracts Accepting Agent 12 Approved Evidence."""
import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ApprovedEvidenceInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    evidence_id: Optional[str] = None
    chunk_id: str
    parent_chunk_id: Optional[str] = None
    document_id: str
    document_version: Optional[int] = None
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    source_filename: Optional[str] = None
    text: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    section_path: Optional[str] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    chunk_index: Optional[int] = None
    retrieval_score: Optional[float] = None
    rerank_score: Optional[float] = None
    relevance_score: Optional[float] = None
    coverage_score: Optional[float] = None
    authority_label: Optional[str] = None
    authority_tier: Optional[int] = None
    authority_metadata: Dict[str, Any] = Field(default_factory=dict)
    effective_from: Optional[str] = None
    effective_until: Optional[str] = None
    retrieval_origin: str = "hybrid"
    supported_components: List[str] = Field(default_factory=list)
    approved: bool = True
    is_revoked: bool = False
    jurisdiction: Optional[str] = None
    department: Optional[str] = None
    document_type: Optional[str] = None
    approval_status: Optional[str] = None
    content_hash: Optional[str] = None
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("chunk_id", "document_id", "tenant_id")
    @classmethod
    def _non_empty_id(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("chunk_id, document_id, and tenant_id must not be empty.")
        return s

    @field_validator("retrieval_score", "rerank_score", "relevance_score", "coverage_score")
    @classmethod
    def _finite_float(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv):
            raise ValueError("Evidence numeric scores must be finite.")
        return fv


class QuestionComponentInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    component_id: str
    question_text: str
    criticality: str = "required"
    covered: bool = True


class RaptorSummaryInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    summary_id: str
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    document_id: str
    document_version: Optional[int] = None
    level: str = "section"  # document | section | subsection
    section_path: Optional[str] = None
    summary_text: str
    leaf_chunk_ids: List[str] = Field(default_factory=list)
    relevance_score: float = 0.5


class Agent13AssembleRequest(BaseModel):
    """Canonical Agent 13 Context Assembly Request."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    request_id: str
    tenant_id: str
    authenticated_user_id: Optional[str] = None
    user_roles: List[str] = Field(default_factory=list)
    group_ids: List[str] = Field(default_factory=list)
    knowledge_base_ids: List[str] = Field(default_factory=list)
    original_query: str
    transformed_queries: List[str] = Field(default_factory=list)
    evidence_status: str = "PASS_TO_GENERATION"
    approved_evidence: List[ApprovedEvidenceInput] = Field(default_factory=list)
    question_components: List[QuestionComponentInput] = Field(default_factory=list)
    retrieval_metadata: Dict[str, Any] = Field(default_factory=dict)
    generation_model: str = "gemini-1.5-flash"
    context_window: Optional[int] = Field(default=None, ge=128)
    system_prompt: str = ""
    conversation_history: List[Dict[str, str]] = Field(default_factory=list)
    instruction_text: str = ""
    tool_context_text: str = ""
    output_reserve: Optional[int] = Field(default=None, ge=32)
    conversation_context_reference: Optional[str] = None
    ordering_strategy: Optional[str] = None
    enable_compression: bool = True
    enable_abstractive_compression: bool = False
    enable_propositions: bool = True
    enable_raptor: bool = True
    enable_mmr: bool = True
    allow_parent_expansion: bool = True
    allow_neighbor_retrieval: bool = True
    raptor_summaries: List[RaptorSummaryInput] = Field(default_factory=list)
    trace_id: Optional[str] = None
    idempotency_key: Optional[str] = None

    @field_validator("request_id", "tenant_id", "original_query")
    @classmethod
    def _non_empty_req_fields(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("request_id, tenant_id, and original_query must not be empty.")
        return s
