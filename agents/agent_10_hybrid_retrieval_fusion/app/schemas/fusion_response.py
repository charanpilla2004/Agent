"""Canonical Agent 10 Output Schema compatible with Downstream Agent 11 Cross-Encoder Reranking."""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class FusionStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    NO_RESULTS = "no_results"
    FAILED = "failed"


class RetrieverContribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retriever: str  # dense | sparse
    query_id: str
    subquestion_id: Optional[str] = None
    query_type: str = "original"
    retrieval_execution_id: str
    original_rank: int
    original_score: float
    score_type: str
    normalized_experimental_score: Optional[float] = None
    retriever_weight: float
    query_weight: float
    rrf_contribution: float
    is_hyde_assisted: bool = False


class HybridFusedCandidate(BaseModel):
    """Unified deduplicated candidate ready for Agent 11 Cross-Encoder Reranking."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    parent_chunk_id: Optional[str] = None
    document_id: str
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    document_version: int = 1
    chunk_version: str = "v1"
    text: str
    parent_text: Optional[str] = None
    retrieval_sources: List[str] = Field(default_factory=list)  # ['dense', 'sparse']
    original_ranks: Dict[str, Optional[int]] = Field(default_factory=dict)  # {'dense': 1, 'sparse': 3}
    original_scores: Dict[str, Optional[float]] = Field(default_factory=dict)  # {'dense': 0.89, 'sparse': 12.4}
    query_ids: List[str] = Field(default_factory=list)
    subquestion_ids: List[str] = Field(default_factory=list)
    retrieval_execution_ids: List[str] = Field(default_factory=list)
    hyde_assisted: bool = False
    individual_fusion_contributions: List[RetrieverContribution] = Field(default_factory=list)
    fusion_score: float
    final_rank: int
    source_metadata: Dict[str, Any] = Field(default_factory=dict)


class FusionMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    algorithm: str
    rrf_k: int
    weights: Dict[str, float]
    aggregation_policy: str
    query_count: int = 0
    dense_result_count: int = 0
    sparse_result_count: int = 0
    unique_candidates: int = 0
    duplicate_count: int = 0
    returned_candidates: int = 0
    dense_only_candidates: int = 0
    sparse_only_candidates: int = 0
    overlap_candidates: int = 0
    rejected_invalid_records: int = 0


class FusionExecutionMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    partial_results: bool = False
    dense_status: str = "UNKNOWN"
    sparse_status: str = "UNKNOWN"
    configuration_version: str = "v1.0.0"
    fusion_latency_ms: float = 0.0
    trace_id: Optional[str] = None
    subquestion_coverage_satisfied: bool = True
    warnings: List[str] = Field(default_factory=list)


class HybridFusionResponse(BaseModel):
    """Canonical Agent 10 Hybrid Retrieval & Fusion Contract."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    request_id: str
    tenant_id: str
    agent: str = "agent_10_hybrid_retrieval_fusion"
    agent_name: str = "Agent 10"
    status: FusionStatus
    fusion_metadata: FusionMetadata
    candidates: List[HybridFusedCandidate] = Field(default_factory=list)
    execution_metadata: FusionExecutionMetadata
    error_details: List[str] = Field(default_factory=list)
