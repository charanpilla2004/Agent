"""Canonical Pydantic v2 Request Schemas Adapted to Agent 14 & Agent 13 Contracts."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agents.agent_15_claim_verification.app.config import settings


class CitationRefInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    citation_id: str
    chunk_id: str
    document_id: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    document_version: Optional[int] = None


class EvidenceChunkInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chunk_id: str
    document_id: str
    text: str
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    document_version: Optional[int] = None
    page_number: Optional[int] = None
    section_path: Optional[str] = None
    content_hash: Optional[str] = None
    effective_date: Optional[str] = None
    expiry_date: Optional[str] = None
    approval_status: Optional[str] = None
    document_status: Optional[str] = None
    authority_level: Optional[str] = None
    authority_tier: Optional[int] = None
    superseded_by: Optional[str] = None
    is_revoked: Optional[bool] = None
    is_draft: Optional[bool] = None
    jurisdiction: Optional[str] = None
    department: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("chunk_id", "document_id", "tenant_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("chunk_id, document_id, and tenant_id must not be empty.")
        return s


class VerificationConfigInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strict_mode: bool = True
    require_citations: bool = True
    max_regeneration_attempts: int = Field(default=settings.MAX_REGENERATION_ATTEMPTS, ge=0, le=5)
    enable_nli: bool = settings.ENABLE_NLI_VERIFICATION
    enable_llm_judge: bool = settings.ENABLE_LLM_JUDGE
    enable_numerical: bool = settings.ENABLE_NUMERICAL_VERIFICATION
    enable_exceptions: bool = settings.ENABLE_EXCEPTION_DETECTION
    reference_date: Optional[str] = None
    auto_trigger_correction: bool = False


class Agent15VerifyRequest(BaseModel):
    """Canonical Agent 15 Verification Input Contract (Supports Section 4 + Agent 14 Integration)."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    tenant_id: str
    user_id: Optional[str] = None
    knowledge_base_id: Optional[str] = None
    authorized_kb_ids: List[str] = Field(default_factory=list)
    user_roles: List[str] = Field(default_factory=list)
    query: str
    generated_answer: str
    citations: List[CitationRefInput] = Field(default_factory=list)
    evidence: List[EvidenceChunkInput] = Field(default_factory=list)
    document_metadata: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    structured_claims: List[Dict[str, Any]] = Field(default_factory=list)
    verification_config: VerificationConfigInput = Field(default_factory=VerificationConfigInput)
    trace_id: Optional[str] = None
    regeneration_attempt: int = Field(default=0, ge=0, le=5)
    idempotency_key: Optional[str] = None

    @field_validator("request_id", "tenant_id", "query")
    @classmethod
    def _non_empty_core(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("request_id, tenant_id, and query must not be empty.")
        return s

    @field_validator("generated_answer")
    @classmethod
    def _answer_size_limit(cls, v: str) -> str:
        if len(v or "") > settings.MAX_ANSWER_CHARS:
            raise ValueError(f"generated_answer exceeds max character limit ({settings.MAX_ANSWER_CHARS}).")
        return v


class ClaimExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    tenant_id: str
    generated_answer: str


class CitationCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    tenant_id: str
    authorized_kb_ids: List[str] = Field(default_factory=list)
    citations: List[CitationRefInput] = Field(default_factory=list)
    evidence: List[EvidenceChunkInput] = Field(default_factory=list)
