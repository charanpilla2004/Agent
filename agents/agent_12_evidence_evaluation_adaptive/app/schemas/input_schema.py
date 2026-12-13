"""Canonical Input Contracts for Agent 12 — Evidence Evaluation & Adaptive Retrieval."""
import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class QueryVariantInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    query_text: str
    method: str = "original"
    subquestion_id: Optional[str] = None
    priority: int = 1


class DecompositionComponentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    component_id: str
    question_text: str
    criticality: str = "required"  # required | critical | optional | conditional
    condition_text: Optional[str] = None
    depends_on: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)


class EvidenceItemInput(BaseModel):
    """Single retrieved & reranked candidate passed into Agent 12 for validation & evaluation."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str
    parent_chunk_id: Optional[str] = None
    document_id: str
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    chunk_text: str
    retrieval_score: Optional[float] = None
    fusion_score: Optional[float] = None
    reranking_score: Optional[float] = None
    reranker_raw_score: Optional[float] = None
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
    authority_metadata: Dict[str, Any] = Field(default_factory=dict)
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    page_number: Optional[int] = None
    section_metadata: Dict[str, Any] = Field(default_factory=dict)
    source_metadata: Dict[str, Any] = Field(default_factory=dict)
    content_hash: Optional[str] = None
    jurisdiction: Optional[str] = None
    department: Optional[str] = None
    superseded_by: Optional[str] = None
    is_revoked: Optional[bool] = None
    is_draft: Optional[bool] = None
    external_source: bool = False
    embedding: Optional[List[float]] = None

    @field_validator("chunk_id", "document_id", "tenant_id")
    @classmethod
    def _non_empty_id(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("Identifier field must not be empty.")
        return s

    @field_validator("retrieval_score", "fusion_score", "reranking_score", "reranker_raw_score")
    @classmethod
    def _finite_optional_float(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv):
            raise ValueError("Evidence scores must be finite numbers.")
        return fv


class ExecutionConstraintsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_retrieval_rounds: int = Field(default=3, ge=1, le=5)
    max_queries_per_round: int = Field(default=4, ge=1, le=10)
    max_total_candidates: int = Field(default=60, ge=1, le=250)
    max_reformulations: int = Field(default=2, ge=0, le=5)
    max_latency_seconds: float = Field(default=15.0, ge=0.5, le=120.0)
    max_repeated_chunk_ratio: float = Field(default=0.80, ge=0.1, le=1.0)
    allow_partial_answer: bool = True
    allow_external_fallback: bool = False
    use_llm_judge: Optional[bool] = None
    max_selected_chunks: int = Field(default=12, ge=1, le=40)


class RetrievalRoundHistoryItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    round_number: int
    strategy: str = "hybrid"
    query_hashes: List[str] = Field(default_factory=list)
    chunk_ids: List[str] = Field(default_factory=list)
    coverage_score: float = 0.0
    relevance_score: float = 0.0
    sufficiency_score: float = 0.0
    decision: Optional[str] = None
    error_type: Optional[str] = None


class Agent12EvaluateRequest(BaseModel):
    """Canonical Agent 12 Evaluation Request Contract."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    tenant_id: str
    user_id: Optional[str] = None
    conversation_id: Optional[str] = None
    original_query: str
    query_variants: List[QueryVariantInput] = Field(default_factory=list)
    query_decomposition: List[DecompositionComponentInput] = Field(default_factory=list)
    retrieved_evidence: List[EvidenceItemInput] = Field(default_factory=list)
    retrieval_metadata: Dict[str, Any] = Field(default_factory=dict)
    knowledge_base_ids: List[str] = Field(default_factory=list)
    document_metadata: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    retrieval_round: int = Field(default=1, ge=1, le=10)
    previous_evaluation_results: List[Dict[str, Any]] = Field(default_factory=list)
    retrieval_history: List[RetrievalRoundHistoryItem] = Field(default_factory=list)
    execution_constraints: ExecutionConstraintsInput = Field(default_factory=ExecutionConstraintsInput)
    policy_override: Optional[Dict[str, Any]] = None
    domain: Optional[str] = None
    intent: Optional[str] = None
    user_roles: List[str] = Field(default_factory=list)
    user_jurisdiction: Optional[str] = None
    user_department: Optional[str] = None
    reference_date: Optional[str] = None
    elapsed_ms_so_far: float = Field(default=0.0, ge=0.0)
    trace_id: Optional[str] = None
    checkpoint_id: Optional[str] = None

    @field_validator("request_id", "tenant_id", "original_query")
    @classmethod
    def _non_empty_core(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("request_id, tenant_id, and original_query must not be empty.")
        return s
