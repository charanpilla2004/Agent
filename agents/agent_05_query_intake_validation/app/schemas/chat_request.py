"""Strict Pydantic v2 request schemas for Agent 05 frontend intake."""
import re
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,63}$")


def _validate_identifier(value: str, field_name: str) -> str:
    if "\x00" in value:
        raise ValueError(f"{field_name} contains illegal null byte")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} cannot be empty or whitespace")
    if not _IDENTIFIER_PATTERN.match(stripped):
        raise ValueError(
            f"{field_name} must be 2-64 chars matching [A-Za-z0-9._:-] and start with alphanumeric"
        )
    return stripped


class ChatMessageRequest(BaseModel):
    """Canonical incoming chat request from frontend.
    Rejects unexpected fields (such as forged tenant_id or user_id) and non-string types.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    conversation_id: StrictStr = Field(
        ...,
        min_length=2,
        max_length=64,
        description="Identifier of an existing conversation owned by caller",
    )
    session_id: StrictStr = Field(
        ...,
        min_length=2,
        max_length=64,
        description="Identifier of caller's active session associated with the conversation",
    )
    message: StrictStr = Field(
        ...,
        description="Raw user query message",
    )

    @field_validator("conversation_id")
    @classmethod
    def check_conversation_id(cls, v: str) -> str:
        return _validate_identifier(v, "conversation_id")

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, v: str) -> str:
        return _validate_identifier(v, "session_id")


class CreateConversationRequest(BaseModel):
    """Optional authenticated helper request to create an owned conversation and active session."""

    model_config = ConfigDict(extra="forbid")

    title: Optional[StrictStr] = Field(default="New RAG Conversation", max_length=200)
    conversation_id: Optional[StrictStr] = Field(default=None, min_length=2, max_length=64)
    session_id: Optional[StrictStr] = Field(default=None, min_length=2, max_length=64)
    session_ttl_minutes: int = Field(default=1440, ge=1, le=10080)

    @field_validator("conversation_id")
    @classmethod
    def check_opt_conv(cls, v: Optional[str]) -> Optional[str]:
        return _validate_identifier(v, "conversation_id") if v is not None else None

    @field_validator("session_id")
    @classmethod
    def check_opt_sess(cls, v: Optional[str]) -> Optional[str]:
        return _validate_identifier(v, "session_id") if v is not None else None
