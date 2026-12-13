"""Immutable Pydantic v2 output schemas produced by Agent 05 for Agent 06."""
from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class ValidatedQueryMetadata(BaseModel):
    """Structured metadata attached to every validated query handoff."""

    model_config = ConfigDict(frozen=True)

    query_char_length: int
    normalized_char_length: int
    query_token_count: int
    language_confidence: Optional[float] = None
    detected_languages: tuple[str, ...] = ()
    api_version: str = "v1"
    agent_version: str = "1.0.0"
    processing_duration_ms: float = 0.0
    correlation_id: str = ""
    auth_method: str = "bearer_jwt"
    document_access_scope: dict[str, Any] = Field(default_factory=dict)
    normalization_policy: dict[str, Any] = Field(default_factory=dict)
    client_ip_hash: str = ""


class ValidatedQuery(BaseModel):
    """Canonical immutable contract emitted by Agent 05 and dispatched to Agent 06."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    trace_id: str
    traceparent: Optional[str] = ""
    tenant_id: str
    user_id: str
    user_role: str
    conversation_id: str
    session_id: str
    original_query: str
    normalized_query: str
    language: str
    language_name: str
    language_status: Literal["SUPPORTED", "UNSUPPORTED", "UNKNOWN", "MIXED_SUPPORTED"]
    received_at: str
    status: Literal["VALIDATED"] = "VALIDATED"
    metadata: ValidatedQueryMetadata


class ChatIntakeResponse(BaseModel):
    """HTTP 200 response contract returned to frontend after validation and dispatch."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    trace_id: str
    tenant_id: str
    user_id: str
    user_role: str
    conversation_id: str
    session_id: str
    original_query: str
    normalized_query: str
    language: str
    language_name: str
    language_status: str
    status: Literal["VALIDATED"] = "VALIDATED"
    received_at: str
    traceparent: Optional[str] = ""
    dispatch_status: str
    next_agent: str
    metadata: ValidatedQueryMetadata
    downstream_payload: Optional[dict[str, Any]] = None
