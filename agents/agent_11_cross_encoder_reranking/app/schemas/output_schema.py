"""Canonical Agent 11 Reranking Output Contracts preserving Full Provenance & Fallback Transparency."""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class AgentStatus(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    DEGRADED = "DEGRADED"
    SKIPPED = "SKIPPED"
    EMPTY = "EMPTY"
    FAILED = "FAILED"


class RerankingOutcomeStatus(str, Enum):
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FALLBACK_TO_FUSION = "FALLBACK_TO_FUSION"
    FALLBACK_SECONDARY_MODEL = "FALLBACK_SECONDARY_MODEL"
    SKIPPED_DISABLED = "SKIPPED_DISABLED"
    EMPTY_INPUT = "EMPTY_INPUT"
    ALL_BELOW_THRESHOLD = "ALL_BELOW_THRESHOLD"
    FAILED = "FAILED"


class OriginalRetrievalScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    fusion_score: float
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    fusion_rank: int


class RerankingScoreDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_score: Optional[float] = None
    normalized_score: Optional[float] = None
    reranker_rank: int
    score_computed: bool = True
    truncated: bool = False
    query_tokens: int = 0
    doc_tokens: int = 0


class RerankedCandidateOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    parent_chunk_id: Optional[str] = None
    document_id: str
    tenant_id: str
    text: str
    original_scores: OriginalRetrievalScores
    reranking: RerankingScoreDetail
    retrieval_sources: List[str] = Field(default_factory=list)
    query_ids: List[str] = Field(default_factory=list)
    subquestion_ids: List[str] = Field(default_factory=list)
    hyde_assisted: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RerankModelSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    model_name: str
    model_revision: str
    tokenizer_revision: str
    device: str = "cpu"
    config_version: str = "v1.0.0"


class RerankStatistics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_count: int = 0
    valid_count: int = 0
    deduplicated_count: int = 0
    reranked_count: int = 0
    filtered_count: int = 0
    selected_count: int = 0
    batch_count: int = 0
    cache_hits: int = 0
    inference_latency_ms: float = 0.0
    latency_ms: float = 0.0
    fallback_used: bool = False


class RerankResponse(BaseModel):
    """Canonical Agent 11 Response emitted to Orchestrator & Downstream Evidence Evaluation Agent."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    agent_id: str = "agent_11_cross_encoder_reranking"
    agent_name: str = "Agent 11"
    request_id: str
    tenant_id: str
    trace_id: Optional[str] = None
    status: AgentStatus
    reranking_status: RerankingOutcomeStatus
    model: RerankModelSummary
    statistics: RerankStatistics = Field(default_factory=RerankStatistics)
    results: List[RerankedCandidateOutput] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
