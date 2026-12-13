"""Structured Domain Exceptions for Agent 9 Sparse Retrieval."""
from typing import Any, Dict, Optional


class Agent9Error(Exception):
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


class SparseValidationError(Agent9Error):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="SPARSE_VALIDATION_ERROR",
            message=message,
            http_status=422,
            retryable=False,
            details=details,
        )


class SparseAccessDeniedError(Agent9Error):
    def __init__(self, message: str = "Missing or unauthorized tenant/ACL security context."):
        super().__init__(
            error_code="SPARSE_ACCESS_DENIED",
            message=message,
            http_status=403,
            retryable=False,
        )


class SparseIndexingError(Agent9Error):
    def __init__(self, message: str, *, retryable: bool = True, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="SPARSE_INDEXING_ERROR",
            message=message,
            http_status=503 if retryable else 422,
            retryable=retryable,
            details=details,
        )


class SearchBackendUnavailableError(Agent9Error):
    def __init__(self, message: str, *, timed_out: bool = False):
        super().__init__(
            error_code="SEARCH_TIMEOUT" if timed_out else "SEARCH_BACKEND_UNAVAILABLE",
            message=message,
            http_status=504 if timed_out else 503,
            retryable=True,
        )
