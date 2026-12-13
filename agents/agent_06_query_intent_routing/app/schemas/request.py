"""Pydantic v2 request and security context schemas for Agent 06."""
from datetime import datetime, timezone
from typing import Any, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ConversationTurn(BaseModel):
    """Single historical conversation turn used strictly for follow-up/context resolution."""

    model_config = ConfigDict(extra="ignore")

    role: str = Field(..., min_length=1, max_length=32)
    content: str = Field(..., min_length=1, max_length=4000)
    timestamp: Optional[str] = None
    domain: Optional[str] = None
    intent: Optional[str] = None


class AuthenticatedContext(BaseModel):
    """Immutable server-verified identity context inherited across sub-queries and plans."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str = Field(..., min_length=1, max_length=64)
    user_roles: tuple[str, ...] = Field(default_factory=lambda: ("user",))
    group_ids: tuple[str, ...] = Field(default_factory=tuple)
    auth_method: str = Field(default="bearer_jwt", max_length=32)
    enforce_document_acl: bool = True

    @field_validator("tenant_id", "user_id")
    @classmethod
    def reject_blank_identifiers(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Identity field cannot be blank.")
        return stripped


class Agent6Request(BaseModel):
    """Canonical Agent 06 input contract adaptable from Agent 05 ValidatedQuery or API input."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = Field(default="1.0.0")
    request_id: str = Field(..., min_length=1, max_length=128)
    trace_id: Optional[str] = Field(default=None, max_length=128)
    traceparent: Optional[str] = Field(default=None, max_length=256)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str = Field(..., min_length=1, max_length=64)
    conversation_id: str = Field(..., min_length=1, max_length=64)
    session_id: str = Field(..., min_length=1, max_length=64)
    query: str = Field(..., min_length=1, max_length=10000)
    original_query: Optional[str] = Field(default=None, max_length=10000)
    language: str = Field(default="en", max_length=16)
    conversation_context: List[ConversationTurn] = Field(default_factory=list)
    user_roles: List[str] = Field(default_factory=lambda: ["user"])
    group_ids: List[str] = Field(default_factory=list)
    document_id: Optional[str] = Field(default=None, max_length=64)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query cannot be empty or whitespace-only.")
        return cleaned

    @field_validator("tenant_id", "user_id", "conversation_id", "session_id")
    @classmethod
    def strip_ids(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier cannot be empty.")
        return cleaned

    def to_authenticated_context(self) -> AuthenticatedContext:
        """Creates an immutable security context locked to verified tenant & user."""
        roles = tuple(str(r).strip().lower() for r in (self.user_roles or ["user"]) if str(r).strip())
        groups = tuple(str(g).strip() for g in (self.group_ids or []) if str(g).strip())
        return AuthenticatedContext(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            user_roles=roles or ("user",),
            group_ids=groups,
            auth_method=str(self.metadata.get("auth_method") or "bearer_jwt"),
            enforce_document_acl=bool(self.metadata.get("enforce_document_acl", True)),
        )

    @classmethod
    def from_validated_query(
        cls,
        validated_query: Any,
        *,
        conversation_context: Optional[List[ConversationTurn]] = None,
        document_id: Optional[str] = None,
    ) -> "Agent6Request":
        """Adapts Agent 05's immutable ValidatedQuery contract directly into Agent6Request."""
        meta = getattr(validated_query, "metadata", None)
        scope = getattr(meta, "document_access_scope", {}) if meta is not None else {}
        group_ids = list(scope.get("group_ids") or [])
        user_role = getattr(validated_query, "user_role", "user")
        return cls(
            request_id=validated_query.request_id,
            trace_id=getattr(validated_query, "trace_id", None),
            traceparent=getattr(validated_query, "traceparent", None),
            tenant_id=validated_query.tenant_id,
            user_id=validated_query.user_id,
            conversation_id=validated_query.conversation_id,
            session_id=validated_query.session_id,
            query=validated_query.normalized_query,
            original_query=validated_query.original_query,
            language=getattr(validated_query, "language", "en"),
            conversation_context=conversation_context or [],
            user_roles=[user_role] if user_role else ["user"],
            group_ids=group_ids,
            document_id=document_id,
            timestamp=getattr(
                validated_query,
                "received_at",
                datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            ),
            metadata={
                "auth_method": getattr(meta, "auth_method", "bearer_jwt") if meta else "bearer_jwt",
                "enforce_document_acl": scope.get("enforce_document_acl", True),
                "language_status": getattr(validated_query, "language_status", "SUPPORTED"),
            },
        )
