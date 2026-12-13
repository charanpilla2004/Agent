"""Output contracts emitted by Agent 04 Vector Indexing & Hybrid Search."""
from typing import Any, Optional
from pydantic import BaseModel, Field


class IndexingQualityMetrics(BaseModel):
    """Quality and completeness metrics for vector indexing."""
    total_chunks_received: int = 0
    dense_vectors_indexed: int = 0
    sparse_vectors_indexed: int = 0
    embedding_failures: int = 0
    index_latency_ms: float = 0.0
    reconciliation_passed: bool = True
    status: str = "COMPLETED"


class VectorIndexManifest(BaseModel):
    """Canonical contract emitted by Agent 04 and consumed by Agent 05 Retrieval."""
    job_id: str = ""
    document_id: str
    tenant_id: str = "default_tenant"
    document_version: int = 1
    index_version: str = "v1"
    status: str = "COMPLETED"
    contract_version: str = "1.0.0"
    dense_collection: str = "rag_chunks_bge_small_v1"
    sparse_collection: str = "rag_sparse_bm25"
    total_vectors_indexed: int = 0
    vector_dimension: int = 384
    model_name: str = "BAAI/bge-small-en-v1.5"
    indexing_quality: IndexingQualityMetrics = Field(default_factory=IndexingQualityMetrics)
    processing_duration_ms: float = 0.0
    created_at: str = ""
    active_version: bool = True
