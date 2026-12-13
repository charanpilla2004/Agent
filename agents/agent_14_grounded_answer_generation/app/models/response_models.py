"""Canonical Structured Output & SSE Event Models for Agent 14."""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_14_grounded_answer_generation.app.models.citation_models import ValidatedCitation
from agents.agent_14_grounded_answer_generation.app.models.claim_models import GeneratedClaim, ValidationSummary


class GenerationStatus(str, Enum):
    ANSWERED = "ANSWERED"
    PARTIALLY_ANSWERED = "PARTIALLY_ANSWERED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTED = "CONFLICTED"
    GENERATION_FAILED = "GENERATION_FAILED"
    SECURITY_BLOCKED = "SECURITY_BLOCKED"


class SubQuestionAnswerRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subquestion_id: str
    question_text: str
    answer: str
    citations: List[str] = Field(default_factory=list)
    status: str = "ANSWERED"  # ANSWERED | INSUFFICIENT | CONFLICTED


class ProviderModelMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    model_version: Optional[str] = None
    temperature: float
    top_p: float
    max_output_tokens: int
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = "stop"
    truncated: bool = False
    latency_ms: float = 0.0


class Agent14GenerateResponse(BaseModel):
    """Canonical Section 11 Agent 14 Structured Grounded Response."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    agent_id: str = "agent_14_grounded_answer_generation"
    agent_version: str = "1.0.0"
    request_id: str
    tenant_id: str
    user_id: Optional[str] = None
    context_package_id: str
    trace_id: str
    answer: str
    status: GenerationStatus
    claims: List[GeneratedClaim] = Field(default_factory=list)
    citations: List[ValidatedCitation] = Field(default_factory=list)
    sub_question_answers: List[SubQuestionAnswerRecord] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    validation_results: ValidationSummary = Field(default_factory=ValidationSummary)
    model_metadata: Optional[ProviderModelMetadata] = None
    prompt_version: str = "v1.0.0"
    prompt_hash: str = ""
    generation_metadata: Dict[str, Any] = Field(default_factory=dict)


class StreamEventType(str, Enum):
    GENERATION_STARTED = "generation_started"
    CONTENT_DELTA = "content_delta"
    CITATION = "citation"
    VALIDATION_STARTED = "validation_started"
    VALIDATION_COMPLETED = "validation_completed"
    GENERATION_COMPLETED = "generation_completed"
    GENERATION_FAILED = "generation_failed"
    GENERATION_CANCELLED = "generation_cancelled"
    HEARTBEAT = "heartbeat"


class SseEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: StreamEventType
    sequence: int
    request_id: str
    trace_id: str
    provisional: bool = True
    data: Dict[str, Any] = Field(default_factory=dict)
