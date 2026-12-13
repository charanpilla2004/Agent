"""Typed Domain & Provider Exceptions for Agent 14."""
from typing import Any, Dict, Optional


class Agent14Error(Exception):
    http_status: int = 400
    error_code: str = "AGENT_14_ERROR"
    transient: bool = False

    def __init__(
        self,
        message: str,
        *,
        error_code: Optional[str] = None,
        http_status: Optional[int] = None,
        transient: Optional[bool] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code:
            self.error_code = error_code
        if http_status:
            self.http_status = http_status
        if transient is not None:
            self.transient = transient
        self.details = details or {}


class Agent14ValidationError(Agent14Error):
    http_status = 422
    error_code = "VALIDATION_ERROR"


class Agent14AuthorizationError(Agent14Error):
    http_status = 403
    error_code = "TENANT_AUTHORIZATION_DENIED"


class Agent14ProviderError(Agent14Error):
    http_status = 502
    error_code = "PROVIDER_ERROR"


class Agent14ProviderAuthError(Agent14ProviderError):
    http_status = 401
    error_code = "PROVIDER_AUTH_ERROR"
    transient = False


class Agent14RateLimitError(Agent14ProviderError):
    http_status = 429
    error_code = "PROVIDER_RATE_LIMIT"
    transient = True


class Agent14TimeoutError(Agent14ProviderError):
    http_status = 504
    error_code = "PROVIDER_TIMEOUT"
    transient = True


class Agent14CircuitOpenError(Agent14ProviderError):
    http_status = 503
    error_code = "PROVIDER_CIRCUIT_OPEN"
    transient = True


class Agent14GroundingError(Agent14Error):
    http_status = 422
    error_code = "GROUNDING_VALIDATION_FAILED"


class Agent14StreamingError(Agent14Error):
    http_status = 500
    error_code = "STREAMING_ERROR"
