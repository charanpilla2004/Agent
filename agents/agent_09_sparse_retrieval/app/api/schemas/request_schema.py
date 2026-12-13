"""Standardized Pydantic v2 Retrieval Request Schemas for Agent 9."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agents.agent_09_sparse_retrieval.app.core.config import settings


class SparseQueryItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query_id: str = Field(..., min_length=1, max_length=128)
    parent_query_id: Optional[str] = Field(default=None, max_length=128)
    original_query_id: Optional[str] = Field(default=None, max_length=128)
    text: str = Field(..., min_length=1, max_length=settings.MAX_QUERY_CHARS)
    type: str = Field(default="original", max_length=64)  # original | rewritten | expanded | rag_fusion | decomposed | sparse
    priority: int = Field(default=1, ge=1, le=20)

    @field_validator("query_id", "text")
    @classmethod
    def check_not_blank(cls, v: str) -> str:
        if "\x00" in v or not v.strip():
            raise ValueError("Query ID and query text cannot be empty or contain null bytes.")
        return v.strip()


class SparseRetrievalPreferences(BaseModel):
    model_config = ConfigDict(extra="ignore")

    top_k: int = Field(default=settings.DEFAULT_TOP_K, ge=1, le=settings.MAX_TOP_K)
    per_query_top_k: Optional[int] = Field(default=None, ge=1, le=settings.MAX_TOP_K)
    exact_match_required: bool = False
    phrase_matching: bool = True
    phrase_slop: int = Field(default=settings.PHRASE_SLOP, ge=0, le=10)
    proximity_matching: bool = True
    fuzzy_matching: bool = settings.FUZZY_ENABLED
    synonym_expansion: bool = True
    boolean_mode: bool = True
    minimum_bm25_score: Optional[float] = Field(default=None, ge=0.0)
    index_name: Optional[str] = Field(default=None, max_length=128)
    domain_hint: Optional[str] = Field(default=None, max_length=64)


class SparseAuthorizationContext(BaseModel):
    """Fail-closed server-verified authorization context derived from JWT + DB."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str = Field(..., min_length=1, max_length=64)
    user_roles: tuple[str, ...] = Field(default_factory=lambda: ("user",))
    group_ids: tuple[str, ...] = Field(default_factory=tuple)
    department: Optional[str] = None
    allowed_classifications: tuple[str, ...] = ("public",)
    authorized_knowledge_base_ids: tuple[str, ...] = Field(default_factory=tuple)
    authorized_document_ids: tuple[str, ...] = Field(default_factory=tuple)
    explicit_deny_document_ids: tuple[str, ...] = Field(default_factory=tuple)
    enforce_document_acl: bool = True


class SparseRetrievalRequest(BaseModel):
    """Canonical Agent 9 Retrieval Input Contract."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1, max_length=128)
    retrieval_id: Optional[str] = Field(default=None, max_length=128)
    trace_id: Optional[str] = Field(default=None, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str = Field(..., min_length=1, max_length=64)
    conversation_id: str = Field(default="DEFAULT", min_length=1, max_length=64)
    original_query: Optional[str] = Field(default=None, max_length=settings.MAX_QUERY_CHARS)
    queries: List[SparseQueryItem] = Field(..., min_length=1, max_length=settings.MAX_QUERIES_PER_REQUEST)
    knowledge_base_ids: List[str] = Field(default_factory=list)
    document_filters: List[str] = Field(default_factory=list)
    metadata_filters: Dict[str, Any] = Field(default_factory=dict)
    sparse_required: bool = True
    decomposition_required: bool = False
    rag_fusion_required: bool = False
    retrieval_preferences: SparseRetrievalPreferences = Field(default_factory=SparseRetrievalPreferences)
    authorization_context: Optional[SparseAuthorizationContext] = None

    @field_validator("request_id", "tenant_id", "user_id", "conversation_id")
    @classmethod
    def clean_identifiers(cls, v: str) -> str:
        c = v.strip()
        if not c or "\x00" in c:
            raise ValueError("Identifiers cannot be blank or contain null bytes.")
        return c

    @model_validator(mode="after")
    def unique_query_ids(self) -> "SparseRetrievalRequest":
        seen = set()
        for q in self.queries:
            if q.query_id in seen:
                raise ValueError(f"Duplicate query_id '{q.query_id}' in sparse retrieval request.")
            seen.add(q.query_id)
        return self
