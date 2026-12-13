"""Job tracking schemas for Agent 04 Vector Indexing lifecycle."""
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    """Finite state machine states for indexing jobs."""
    QUEUED = "QUEUED"
    PREPARING = "PREPARING"
    EMBEDDING = "EMBEDDING"
    UPSERTING = "UPSERTING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class IndexingJobRecord(BaseModel):
    """Persistent tracking state for vector indexing operations."""
    job_id: str
    tenant_id: str = "default_tenant"
    document_id: str
    document_version: int = 1
    index_version: str = "v1"
    status: str = JobStatus.QUEUED.value
    total_chunks: int = 0
    processed_chunks: int = 0
    failed_chunks: int = 0
    collection_name: str = "rag_chunks_bge_small_v1"
    model_name: str = "BAAI/bge-small-en-v1.5"
    dimension: int = 384
    error_message: Optional[str] = None
    created_at: str
    updated_at: str
    custom_metadata: dict[str, Any] = Field(default_factory=dict)
