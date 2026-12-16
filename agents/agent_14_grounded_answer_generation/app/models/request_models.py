"""Canonical Agent 14 Request, Evidence & Sub-Question Pydantic v2 Input Contracts."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ContextEvidenceItemInput(BaseModel):
    """Normalized approved evidence unit passed from Agent 13 Context Package."""

    model_config = ConfigDict(extra="ignore")

    evidence_id: Optional[str] = None
    chunk_id: str
    document_id: str
    document_name: Optional[str] = None
    source: str = "hybrid"
    page: Optional[int] = None
    section: Optional[str] = None
    text: str
    document_version: Optional[int] = None
    effective_date: Optional[str] = None
    expiry_date: Optional[str] = None
    superseded: bool = False
    authority_label: Optional[str] = None
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    priority_class: str = "SUPPORTING"
    supported_components: List[str] = Field(default_factory=list)
    exception_ids: List[str] = Field(default_factory=list)
    conflict_ids: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("chunk_id", "document_id", "tenant_id")
    @classmethod
    def _non_empty_ids(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("chunk_id, document_id, and tenant_id must not be empty.")
        return s


class ContextConflictInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    conflict_id: str
    topic_key: str
    evidence_ids: List[str] = Field(default_factory=list)
    document_ids: List[str] = Field(default_factory=list)
    conflicting_values: List[str] = Field(default_factory=list)
    resolution_status: str = "UNRESOLVED"
    explanation: str = ""


class DecomposedSubQuestionInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    subquestion_id: str
    question_text: str
    depends_on: List[str] = Field(default_factory=list)
    criticality: str = "required"
    assigned_chunk_ids: List[str] = Field(default_factory=list)


class GenerationConfigInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Optional[str] = None
    model: Optional[str] = None
    task_profile: str = "factual_qa"
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_output_tokens: Optional[int] = Field(default=None, ge=64, le=16384)
    stop_sequences: List[str] = Field(default_factory=list)
    structured_output: bool = True
    streaming: bool = False
    validated_streaming: bool = True
    timeout_seconds: Optional[float] = Field(default=None, ge=0.5, le=120.0)
    max_retries: Optional[int] = Field(default=None, ge=0, le=5)
    allowed_providers: Optional[List[str]] = None
    local_only_residency: Optional[bool] = None
    allow_extractive_fallback: bool = False


class Agent14GenerateRequest(BaseModel):
    """Canonical Agent 14 Grounded Generation Input Request (Adapted from Agent 13 ContextPackage)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    request_id: str
    tenant_id: str
    user_id: Optional[str] = None
    conversation_id: Optional[str] = None
    knowledge_base_id: Optional[str] = None
    authorized_kb_ids: List[str] = Field(default_factory=list)
    original_query: str
    evidence_status: str = "READY_FOR_GENERATION"
    context_package_id: str
    evidence: List[ContextEvidenceItemInput] = Field(default_factory=list)
    conflicts: List[ContextConflictInput] = Field(default_factory=list)
    sub_questions: List[DecomposedSubQuestionInput] = Field(default_factory=list)
    conversation_history: List[Dict[str, str]] = Field(default_factory=list)
    conversation_memory_context: str = ""
    generation_config: GenerationConfigInput = Field(default_factory=GenerationConfigInput)
    context_window_limit: Optional[int] = Field(default=None, ge=256)
    trace_id: Optional[str] = None
    idempotency_key: Optional[str] = None

    @field_validator("request_id", "tenant_id", "original_query", "context_package_id")
    @classmethod
    def _non_empty_core(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("request_id, tenant_id, original_query, and context_package_id must not be empty.")
        return s
