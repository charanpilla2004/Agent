"""Consistent structured error response schemas for Agent 05."""
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """Machine-readable error code, human-safe message, and optional non-sensitive details."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Canonical failure contract emitted by Agent 05."""

    request_id: str
    trace_id: Optional[str] = None
    status: Literal["REJECTED"] = "REJECTED"
    error: ErrorDetail
