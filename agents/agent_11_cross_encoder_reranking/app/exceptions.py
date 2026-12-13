"""Structured Domain Exceptions for Agent 11 Cross-Encoder Reranking."""
from typing import Any, Dict, Optional


class Agent11Error(Exception):
    def __init__(
        self,
        *,
        error_code: str,
        message: str,
        http_status: int = 400,
        retryable: bool = False,
        details: Optional[Dict[str, Any]] = None,
    ):
        self.error_code = error_code
        self.message = message
        self.http_status = http_status
        self.retryable = retryable
        self.details = details or {}
        super().__init__(message)


class RerankValidationError(Agent11Error):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="RERANK_VALIDATION_ERROR",
            message=message,
            http_status=422,
            retryable=False,
            details=details,
        )


class RerankSecurityError(Agent11Error):
    def __init__(self, message: str = "Tenant or model configuration authorization failed."):
        super().__init__(
            error_code="RERANK_SECURITY_ERROR",
            message=message,
            http_status=403,
            retryable=False,
        )


class ModelUnavailableError(Agent11Error):
    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(
            error_code="MODEL_UNAVAILABLE",
            message=message,
            http_status=503,
            retryable=retryable,
        )


class InferenceExecutionError(Agent11Error):
    def __init__(self, message: str, *, timed_out: bool = False, retryable: bool = True):
        super().__init__(
            error_code="INFERENCE_TIMEOUT" if timed_out else "INFERENCE_FAILED",
            message=message,
            http_status=504 if timed_out else 503,
            retryable=retryable,
        )
