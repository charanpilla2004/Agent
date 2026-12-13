"""Schemas for vector points, payloads, and batch upsert operations."""
from typing import Any, Optional
from pydantic import BaseModel, Field


class VectorPayload(BaseModel):
    """Rich searchable payload stored alongside the dense embedding vector in ChromaDB."""
    point_id: str
    chunk_id: str
    tenant_id: str = "default_tenant"
    document_id: str
    document_version: int = 1
    index_version: str = "v1"
    text: str
    embedding_text: str
    document_title: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    source_type: Optional[str] = None
    token_count: int = 0
    content_hash: str = ""
    bm25_tokens: dict[str, int] = Field(default_factory=dict)
    is_active: bool = True
    indexed_at: str = ""


class VectorPoint(BaseModel):
    """Vector entity representing a point for ChromaDB collection upsertion."""
    id: str = Field(..., description="Deterministic UUID5 string representation")
    vector: list[float] = Field(..., description="High-dimensional dense vector (normalized L2)")
    payload: dict[str, Any] = Field(default_factory=dict, description="Metadata payload for hybrid filtering")


class VectorBatch(BaseModel):
    """Bounded batch container for robust upsertion and retry checkpointing."""
    batch_index: int
    total_batches: int
    collection_name: str
    points: list[VectorPoint] = Field(default_factory=list)
