"""Typed Domain & Security Exceptions for Agent 15."""
from typing import Any, Dict, Optional


class Agent15Error(Exception):
    http_status: int = 400
    error_code: str = "AGENT_15_ERROR"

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


class Agent15ValidationError(Agent15Error):
    http_status = 422
    error_code = "INVALID_VERIFICATION_INPUT"


class Agent15SecurityError(Agent15Error):
    http_status = 403
    error_code = "SECURITY_BLOCKED"


class Agent15TimeoutError(Agent15Error):
    http_status = 504
    error_code = "VERIFICATION_TIMEOUT"


class Agent15DependencyError(Agent15Error):
    http_status = 503
    error_code = "DEPENDENCY_UNAVAILABLE"
