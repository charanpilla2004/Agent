"""Pydantic v2 Indexing & Lifecycle Schemas for Agent 9."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_09_sparse_retrieval.app.core.constants import SparseIndexingStatus


class SparseChunkInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chunk_id: str = Field(..., min_length=1, max_length=64)
    document_id: str = Field(..., min_length=1, max_length=64)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    parent_chunk_id: Optional[str] = Field(default=None, max_length=64)
    document_version: int = Field(default=1, ge=1)
    knowledge_base_id: Optional[str] = Field(default=None, max_length=64)
    domain: str = Field(default="GENERAL", max_length=64)
    subdomain: Optional[str] = Field(default="OVERVIEW", max_length=64)
    document_type: str = Field(default="GENERAL", max_length=64)
    department: Optional[str] = Field(default=None, max_length=64)
    language: str = Field(default="en", max_length=16)
    document_status: str = Field(default="INDEXED", max_length=32)
    is_active: bool = True
    sensitivity_level: str = Field(default="public", max_length=32)
    allowed_roles: List[str] = Field(default_factory=list)
    allowed_group_ids: List[str] = Field(default_factory=list)
    effective_date: Optional[str] = Field(default=None, max_length=32)
    page_number: int = Field(default=1, ge=1)
    chunk_type: str = Field(default="child", max_length=32)
    title: str = ""
    section_heading: str = ""
    keywords: List[str] = Field(default_factory=list)
    body: str = Field(..., min_length=1)
    content_hash: Optional[str] = None
    custom_metadata: Dict[str, Any] = Field(default_factory=dict)


class SparseIndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=1, max_length=64)
    document_id: str = Field(..., min_length=1, max_length=64)
    document_version: int = Field(default=1, ge=1)
    index_name: Optional[str] = Field(default=None, max_length=128)
    deactivate_previous_versions: bool = True
    chunks: List[SparseChunkInput] = Field(..., min_length=1)


class SparseBulkIndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=1, max_length=64)
    index_name: Optional[str] = Field(default=None, max_length=128)
    batch_size: Optional[int] = Field(default=None, ge=1, le=2000)
    documents: List[SparseIndexRequest] = Field(..., min_length=1)


class SparseIndexResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    tenant_id: str
    document_id: str
    document_version: int
    index_name: str
    index_version: str
    status: SparseIndexingStatus
    total_chunks: int
    indexed_chunks: int
    skipped_idempotent_chunks: int = 0
    failed_chunks: int = 0
    errors: List[str] = Field(default_factory=list)
    latency_ms: float = 0.0
