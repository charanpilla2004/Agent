"""Standardized Pydantic v2 Input Contracts Adapted cleanly from Agent 10 Output."""
import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agents.agent_11_cross_encoder_reranking.app.config.reranker_config import ThresholdPolicy
from agents.agent_11_cross_encoder_reranking.app.config.settings import settings


class RerankCandidateInput(BaseModel):
    """Canonical candidate input aligned directly with Agent 10's HybridFusedCandidate."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str = Field(..., min_length=1, max_length=128)
    parent_chunk_id: Optional[str] = Field(default=None, max_length=128)
    document_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    knowledge_base_id: Optional[str] = Field(default=None, max_length=64)
    document_version: int = Field(default=1, ge=1)
    chunk_version: str = Field(default="v1", max_length=32)
    text: str = Field(..., min_length=1, max_length=settings.MAX_TEXT_CHARS)
    parent_text: Optional[str] = None
    fusion_score: float = Field(default=0.0)
    fusion_rank: int = Field(default=1, ge=1)
    dense_rank: Optional[int] = Field(default=None, ge=1)
    sparse_rank: Optional[int] = Field(default=None, ge=1)
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    retrieval_sources: List[str] = Field(default_factory=list)
    query_ids: List[str] = Field(default_factory=list)
    subquestion_ids: List[str] = Field(default_factory=list)
    hyde_assisted: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("chunk_id", "document_id", "tenant_id")
    @classmethod
    def check_clean_ids(cls, v: str) -> str:
        c = v.strip()
        if not c or "\x00" in c:
            raise ValueError("Candidate identifiers cannot be blank or contain null bytes.")
        return c

    @field_validator("fusion_score")
    @classmethod
    def check_finite_fusion_score(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("fusion_score must be a finite number (no NaN/Inf).")
        return float(v)


class RerankConfigInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = settings.AGENT_11_ENABLED
    model_id: str = settings.DEFAULT_MODEL_ID
    top_n: int = Field(default=settings.DEFAULT_TOP_N, ge=1, le=100)
    batch_size: int = Field(default=settings.BATCH_SIZE, ge=1, le=256)
    timeout_seconds: float = Field(default=settings.INFERENCE_TIMEOUT_SECONDS, ge=0.1, le=120.0)
    fallback_enabled: bool = True
    context_enrichment_enabled: bool = settings.CONTEXT_ENRICHMENT_ENABLED
    threshold: Optional[float] = None
    normalized_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    threshold_policy: ThresholdPolicy = settings.THRESHOLD_POLICY
    diversity_enabled: bool = settings.DIVERSITY_ENABLED
    diversity_max_per_doc: int = Field(default=settings.DIVERSITY_MAX_PER_DOC, ge=1, le=50)
    diversity_mmr_lambda: float = Field(default=settings.DIVERSITY_MMR_LAMBDA, ge=0.0, le=1.0)
    use_cache: bool = settings.CACHE_ENABLED


class RerankRequest(BaseModel):
    """Canonical Agent 11 Request Contract fed directly from Agent 10 or API callers."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    trace_id: Optional[str] = Field(default=None, max_length=128)
    original_query: str = Field(..., min_length=1, max_length=settings.MAX_QUERY_CHARS)
    query_type: Optional[str] = Field(default=None, max_length=64)
    subqueries: Dict[str, str] = Field(default_factory=dict)
    knowledge_base_ids: List[str] = Field(default_factory=list)
    candidates: List[RerankCandidateInput] = Field(default_factory=list)
    config: RerankConfigInput = Field(default_factory=RerankConfigInput)
    authorized_document_ids: List[str] = Field(default_factory=list)

    @field_validator("request_id", "tenant_id", "original_query")
    @classmethod
    def check_clean(cls, v: str) -> str:
        c = v.strip()
        if not c or "\x00" in c:
            raise ValueError("request_id, tenant_id, and original_query cannot be blank.")
        return c
