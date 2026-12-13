"""Pydantic schemas for Document representations and API payloads."""
from datetime import datetime, timezone
from typing import Any
from pydantic import BaseModel, Field

from multi_agent_rag.shared.common.constants import DocumentStatus, PipelineType


class DocumentUploadResponse(BaseModel):
    """Response returned immediately upon document upload."""
    document_id: str
    job_id: str
    tenant_id: str
    file_name: str
    file_size_bytes: int
    mime_type: str
    file_hash: str
    status: DocumentStatus
    message: str = "Document successfully accepted for asynchronous processing"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DocumentQueryFilter(BaseModel):
    """Filters for querying document registry."""
    tenant_id: str | None = None
    status: DocumentStatus | None = None
    mime_type: str | None = None
    created_after: datetime | None = None
    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class DocumentResponse(BaseModel):
    """Detailed document state including processing status and storage references."""
    document_id: str
    version: int
    tenant_id: str
    file_name: str
    file_hash: str
    mime_type: str
    file_size_bytes: int
    status: DocumentStatus
    pipeline_type: PipelineType | None = None
    total_pages: int = 0
    raw_storage_path: str
    manifest_storage_path: str | None = None
    error_message: str | None = None
    custom_metadata: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime

