"""Structured domain exceptions and HTTP error mapping for Agent 05."""
from typing import Any, Optional
from fastapi import status


class Agent05Error(Exception):
    """Base deterministic exception for Query Intake & Validation."""

    def __init__(
        self,
        code: str,
        message: str,
        http_status: int = status.HTTP_400_BAD_REQUEST,
        details: Optional[dict[str, Any]] = None,
        retry_after_seconds: Optional[int] = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.details = details or {}
        self.retry_after_seconds = retry_after_seconds


class AuthenticationError(Agent05Error):
    """Raised when JWT token is missing, malformed, expired, or user is inactive."""

    def __init__(self, code: str = "UNAUTHORIZED", message: str = "Authentication required.", details: Optional[dict[str, Any]] = None):
        super().__init__(
            code=code,
            message=message,
            http_status=status.HTTP_401_UNAUTHORIZED,
            details=details,
        )


class AuthorizationError(Agent05Error):
    """Raised on conversation/session ownership mismatch or cross-tenant violation."""

    def __init__(self, code: str = "FORBIDDEN", message: str = "Access denied.", details: Optional[dict[str, Any]] = None):
        super().__init__(
            code=code,
            message=message,
            http_status=status.HTTP_403_FORBIDDEN,
            details=details,
        )


class SchemaValidationError(Agent05Error):
    """Raised when Pydantic request schema validation fails."""

    def __init__(self, code: str = "INVALID_REQUEST_SCHEMA", message: str = "Request schema validation failed.", details: Optional[dict[str, Any]] = None):
        super().__init__(
            code=code,
            message=message,
            http_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            details=details,
        )


class MalformedInputError(Agent05Error):
    """Raised on malformed JSON, control bytes, null bytes, or invalid encoding."""

    def __init__(
        self,
        code: str = "MALFORMED_INPUT",
        message: str = "Malformed request payload.",
        http_status: int = status.HTTP_400_BAD_REQUEST,
        details: Optional[dict[str, Any]] = None,
    ):
        super().__init__(code=code, message=message, http_status=http_status, details=details)


class QueryLengthError(Agent05Error):
    """Raised when query is empty, whitespace-only, or exceeds char/token limits."""

    def __init__(self, code: str = "QUERY_TOO_LONG", message: str = "The query exceeds the configured maximum length.", details: Optional[dict[str, Any]] = None):
        super().__init__(
            code=code,
            message=message,
            http_status=status.HTTP_400_BAD_REQUEST,
            details=details,
        )


class UnsupportedLanguageError(Agent05Error):
    """Raised when query language is outside configured SUPPORTED_LANGUAGES."""

    def __init__(self, code: str = "UNSUPPORTED_LANGUAGE", message: str = "Query language is not supported.", details: Optional[dict[str, Any]] = None):
        super().__init__(
            code=code,
            message=message,
            http_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            details=details,
        )


class RateLimitExceededError(Agent05Error):
    """Raised when per-user, per-tenant, or per-IP rate limits are exceeded."""

    def __init__(
        self,
        message: str = "Rate limit exceeded. Please retry later.",
        retry_after_seconds: int = 60,
        details: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            code="RATE_LIMIT_EXCEEDED",
            message=message,
            http_status=status.HTTP_429_TOO_MANY_REQUESTS,
            details=details,
            retry_after_seconds=retry_after_seconds,
        )


class IdempotencyConflictError(Agent05Error):
    """Raised when an idempotency key is reused with a different request payload."""

    def __init__(self, message: str = "Idempotency key reused with a conflicting request payload.", details: Optional[dict[str, Any]] = None):
        super().__init__(
            code="IDEMPOTENCY_CONFLICT",
            message=message,
            http_status=status.HTTP_409_CONFLICT,
            details=details,
        )


class DependencyUnavailableError(Agent05Error):
    """Raised when a required backend dependency (DB, Redis, Agent 06) fails."""

    def __init__(self, code: str = "DEPENDENCY_UNAVAILABLE", message: str = "Required service dependency is temporarily unavailable.", details: Optional[dict[str, Any]] = None):
        super().__init__(
            code=code,
            message=message,
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
            details=details,
        )
