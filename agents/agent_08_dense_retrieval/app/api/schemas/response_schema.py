"""Standardized Downstream Response Schema for Agent 8 Dense Retrieval."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_08_dense_retrieval.app.core.constants import RetrievalStatus


class SourceMetadataSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    document_name: Optional[str] = None
    document_version: int = 1
    version_status: str = "active"
    knowledge_base_id: Optional[str] = None
    page_number: int = 1
    section_title: Optional[str] = None
    domain: Optional[str] = None
    subdomain: Optional[str] = None
    classification: str = "public"
    source_hash: Optional[str] = None
    ingestion_version: str = "v1"


class RetrievalCandidateMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    embedding_model: str
    embedding_model_id: str
    embedding_model_version: str
    collection: str
    representation: str = "child"  # child | parent | child_with_parent | table | code | section
    chunk_type: str = "child"
    rank_per_query: Dict[str, int] = Field(default_factory=dict)
    raw_scores_per_query: Dict[str, float] = Field(default_factory=dict)


class RetrievedCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    parent_chunk_id: Optional[str] = None
    query_ids: List[str] = Field(default_factory=list)
    originating_query_ids: List[str] = Field(default_factory=list)
    text: str
    parent_text: Optional[str] = None
    parent_section: Optional[str] = None
    similarity_score: float
    distance_score: Optional[float] = None
    source: SourceMetadataSchema
    retrieval_metadata: RetrievalCandidateMetadata


class RetrievalStatistics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queries_processed: int = 0
    queries_succeeded: int = 0
    queries_failed: int = 0
    total_candidates: int = 0
    final_candidates: int = 0
    parent_chunks_expanded: int = 0
    cache_hits: int = 0
    embedding_latency_ms: float = 0.0
    search_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    min_score: Optional[float] = None
    max_score: Optional[float] = None
    mean_score: Optional[float] = None


class DenseRetrievalResponse(BaseModel):
    """Canonical Agent 8 output contract ready for Sparse/Hybrid Fusion or Downstream Ranking."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    agent_name: str = "Agent 8"
    request_id: str
    retrieval_id: str
    tenant_id: str
    status: RetrievalStatus
    results: List[RetrievedCandidate] = Field(default_factory=list)
    per_query_results: Dict[str, List[RetrievedCandidate]] = Field(default_factory=dict)
    statistics: RetrievalStatistics = Field(default_factory=RetrievalStatistics)
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    trace_id: Optional[str] = None
