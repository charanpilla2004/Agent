"""Standardized Pydantic v2 Request Schemas for Agent 8 Dense Retrieval."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.core.constants import RepresentationMode, SearchMode


class DenseQueryItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query_id: str = Field(..., min_length=1, max_length=128)
    parent_query_id: Optional[str] = Field(default=None, max_length=128)
    original_query_id: Optional[str] = Field(default=None, max_length=128)
    text: str = Field(..., min_length=1, max_length=settings.MAX_QUERY_CHARS)
    type: str = Field(default="original", max_length=64)  # original | rewritten | expanded | rag_fusion | decomposed | multi_hop | hyde
    priority: int = Field(default=1, ge=1, le=20)
    precomputed_vector: Optional[List[float]] = None

    @field_validator("query_id", "text")
    @classmethod
    def check_not_blank(cls, v: str) -> str:
        if "\x00" in v or not v.strip():
            raise ValueError("Query ID and query text cannot be blank or contain null bytes.")
        return v.strip()


class RetrievalPreferencesSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: str = Field(default="Dense", max_length=32)
    search_mode: SearchMode = SearchMode.APPROXIMATE
    representation: RepresentationMode = RepresentationMode.CHILD_WITH_PARENT
    top_k: int = Field(default=settings.DEFAULT_TOP_K, ge=1, le=settings.MAX_TOP_K)
    per_query_top_k: Optional[int] = Field(default=None, ge=1, le=settings.MAX_TOP_K)
    minimum_score: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    parent_expansion: bool = settings.PARENT_EXPANSION_ENABLED
    hnsw_ef: int = Field(default=settings.DEFAULT_HNSW_EF, ge=10, le=1000)
    max_per_document: Optional[int] = Field(default=None, ge=1, le=50)
    collection_name: Optional[str] = Field(default=None, max_length=128)
    model_id: Optional[str] = Field(default=None, max_length=64)


class TrustedAuthorizationContext(BaseModel):
    """Server-verified authorization scope derived exclusively from backend JWT + DB."""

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


class DenseRetrievalRequest(BaseModel):
    """Pydantic v2 contract for Agent 8 accepting Agent 7 outputs or direct API calls."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1, max_length=128)
    retrieval_id: Optional[str] = Field(default=None, max_length=128)
    trace_id: Optional[str] = Field(default=None, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str = Field(..., min_length=1, max_length=64)
    conversation_id: str = Field(default="DEFAULT", min_length=1, max_length=64)
    original_query: Optional[str] = Field(default=None, max_length=settings.MAX_QUERY_CHARS)
    queries: List[DenseQueryItem] = Field(..., min_length=1, max_length=settings.MAX_QUERIES_PER_REQUEST)
    knowledge_base_ids: List[str] = Field(default_factory=list)
    document_filters: List[str] = Field(default_factory=list)
    metadata_filters: Dict[str, Any] = Field(default_factory=dict)
    decomposition_required: bool = False
    rag_fusion_required: bool = False
    retrieval_preferences: RetrievalPreferencesSchema = Field(default_factory=RetrievalPreferencesSchema)
    execution_context: Dict[str, Any] = Field(default_factory=dict)
    authorized_scope: Optional[TrustedAuthorizationContext] = None

    @field_validator("request_id", "tenant_id", "user_id", "conversation_id")
    @classmethod
    def check_clean_ids(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned or "\x00" in cleaned:
            raise ValueError("Identifiers cannot be blank or contain null bytes.")
        return cleaned

    @model_validator(mode="after")
    def validate_unique_query_ids(self) -> "DenseRetrievalRequest":
        seen = set()
        for q in self.queries:
            if q.query_id in seen:
                raise ValueError(f"Duplicate query_id '{q.query_id}' in retrieval request.")
            seen.add(q.query_id)
        return self
