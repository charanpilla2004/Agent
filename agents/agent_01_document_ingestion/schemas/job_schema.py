"""Schemas for background Celery processing jobs and status tracking."""
from datetime import datetime, timezone
from typing import Any
from pydantic import BaseModel, Field

from multi_agent_rag.shared.common.constants import DocumentStatus, ProcessingStage


class ProcessingJobCreate(BaseModel):
    """Payload to record a new processing job."""
    job_id: str
    document_id: str
    tenant_id: str
    stage: ProcessingStage = ProcessingStage.INGESTION
    status: DocumentStatus = DocumentStatus.RECEIVED
    progress_percentage: float = 0.0


class ProcessingJobResponse(BaseModel):
    """Detailed response for checking processing job status."""
    job_id: str
    document_id: str
    tenant_id: str
    status: DocumentStatus
    stage: ProcessingStage
    progress_percentage: float = Field(..., ge=0.0, le=100.0)
    current_step: str = ""
    error_message: str | None = None
    manifest_url: str | None = None
    execution_logs: list[dict[str, Any]] = Field(default_factory=list)
    step_telemetry: dict[str, Any] = Field(default_factory=dict)
    error_details: dict[str, Any] | None = None
    downstream_event: dict[str, Any] | None = None
    document_info: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime

