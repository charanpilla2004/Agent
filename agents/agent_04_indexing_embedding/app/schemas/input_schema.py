"""Input schemas for Agent 04 Vector Indexing & Hybrid Search.
Accepts structured chunk records and manifests from Agent 03.
"""
from typing import Any, Optional
from pydantic import BaseModel, Field


class EnrichedChunkRecord(BaseModel):
    """Canonical chunk contract emitted by Agent 03 and received by Agent 04."""
    chunk_id: str = Field(..., description="Unique chunk identifier (e.g. chk_c_...)")
    tenant_id: str = Field(default="default_tenant", description="Multi-tenant identifier")
    document_id: str = Field(..., description="Parent document UUID")
    document_version: int = Field(default=1, description="Document revision version")
    text: str = Field(..., description="Original raw cleaned text (strictly preserved)")
    embedding_text: Optional[str] = Field(default=None, description="Preprocessed contextual text for embedding")
    document_title: Optional[str] = Field(default=None, description="Title of parent document")
    page_number: Optional[int] = Field(default=1, description="Origin page number")
    section: Optional[str] = Field(default=None, description="Hierarchical section path")
    source_type: Optional[str] = Field(default="pdf", description="Document source type")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary chunk metadata")
    extraction_version: str = Field(default="v1", description="Extraction engine version")


class IndexingRequest(BaseModel):
    """Payload to initiate a document vector indexing job."""
    document_id: str = Field(..., description="Document identifier")
    tenant_id: str = Field(default="default_tenant", description="Tenant partition")
    document_version: int = Field(default=1, description="Document revision number")
    index_version: str = Field(default="v1", description="Index schema version")
    collection_name: Optional[str] = Field(default=None, description="Target vector collection name")
    chunks: list[EnrichedChunkRecord] = Field(default_factory=list, description="List of enriched chunk records")
