"""Typed Exceptions for Agent 12 — Evidence Evaluation & Adaptive Retrieval."""
from typing import Any, Dict, Optional


class Agent12Error(Exception):
    """Base error for Agent 12 with HTTP status & structured detail code."""

    http_status: int = 400
    error_code: str = "AGENT_12_ERROR"

    def __init__(
        self,
        message: str,
        *,
        error_code: Optional[str] = None,
        http_status: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code:
            self.error_code = error_code
        if http_status:
            self.http_status = http_status
        self.details = details or {}


class Agent12SecurityViolationError(Agent12Error):
    """Raised immediately on cross-tenant evidence mismatch or authorization violation."""

    http_status = 403
    error_code = "TENANT_SECURITY_BLOCK"


class Agent12ValidationError(Agent12Error):
    """Raised when evaluation input fails structural or semantic validation."""

    http_status = 422
    error_code = "INVALID_EVALUATION_REQUEST"


class Agent12DependencyError(Agent12Error):
    """Raised when a required downstream/upstream service encounters an unrecoverable error."""

    http_status = 502
    error_code = "DOWNSTREAM_DEPENDENCY_ERROR"
