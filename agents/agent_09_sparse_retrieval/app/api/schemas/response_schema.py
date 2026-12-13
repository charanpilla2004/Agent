"""Standardized Agent 9 Output Schemas preserving Raw BM25 & Exact Signals separately."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_09_sparse_retrieval.app.core.constants import SparseRetrievalStatus


class SparseSignalBreakdown(BaseModel):
    """Independent lexical match signals preserved separately from BM25 & compatible with RRF."""

    model_config = ConfigDict(extra="forbid")

    bm25_raw: float
    exact_keyword_match: bool = False
    exact_identifier_match: bool = False
    phrase_match: bool = False
    proximity_match: bool = False
    title_match: bool = False
    heading_match: bool = False
    lexical_rank: int
    fuzzy_match_used: bool = False
    boolean_satisfied: bool = True
    matched_field_boosts: Dict[str, float] = Field(default_factory=dict)


class SparseSourceMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    document_name: Optional[str] = None
    document_version: int = 1
    knowledge_base_id: Optional[str] = None
    domain: Optional[str] = None
    subdomain: Optional[str] = None
    department: Optional[str] = None
    classification: str = "public"
    language: str = "en"
    page_number: int = 1
    section_title: Optional[str] = None
    effective_date: Optional[str] = None
    content_hash: Optional[str] = None


class SparseRetrievedCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    parent_chunk_id: Optional[str] = None
    document_id: str
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    document_version: int = 1
    query_ids: List[str] = Field(default_factory=list)
    originating_query_ids: List[str] = Field(default_factory=list)
    text: str
    matched_terms: List[str] = Field(default_factory=list)
    identifier_matches: List[str] = Field(default_factory=list)
    bm25_raw: float
    lexical_rank: int
    ranking_score: float
    signals: SparseSignalBreakdown
    source: SparseSourceMetadata
    rank_per_query: Dict[str, int] = Field(default_factory=dict)
    raw_bm25_per_query: Dict[str, float] = Field(default_factory=dict)


class SparseRetrievalStatistics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queries_processed: int = 0
    queries_succeeded: int = 0
    queries_failed: int = 0
    total_candidates: int = 0
    final_candidates: int = 0
    cache_hits: int = 0
    query_processing_latency_ms: float = 0.0
    search_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    min_bm25: Optional[float] = None
    max_bm25: Optional[float] = None
    mean_bm25: Optional[float] = None


class SparseRetrievalResponse(BaseModel):
    """Canonical Agent 9 output contract compatible with downstream Agent 10 RRF fusion."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    agent_id: str = "agent_09_sparse_retrieval"
    agent_name: str = "Agent 9"
    retrieval_method: str = "BM25_LEXICAL"
    status: SparseRetrievalStatus
    request_id: str
    retrieval_id: str
    tenant_id: str
    original_query: Optional[str] = None
    normalized_query: Optional[str] = None
    index_name: str
    index_version: str
    analyzer_version: str
    results: List[SparseRetrievedCandidate] = Field(default_factory=list)
    per_query_results: Dict[str, List[SparseRetrievedCandidate]] = Field(default_factory=dict)
    statistics: SparseRetrievalStatistics = Field(default_factory=SparseRetrievalStatistics)
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    trace_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
