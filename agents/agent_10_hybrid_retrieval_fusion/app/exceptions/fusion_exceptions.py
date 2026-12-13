"""Structured Domain Exceptions for Agent 10 Hybrid Retrieval & Fusion."""
from typing import Any, Dict, Optional


class Agent10Error(Exception):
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


class FusionValidationError(Agent10Error):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="FUSION_VALIDATION_ERROR",
            message=message,
            http_status=422,
            retryable=False,
            details=details,
        )


class FusionTenantSecurityError(Agent10Error):
    def __init__(self, message: str = "Tenant isolation or authorization validation failed."):
        super().__init__(
            error_code="FUSION_TENANT_SECURITY_ERROR",
            message=message,
            http_status=403,
            retryable=False,
        )


class FusionConfigurationError(Agent10Error):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="FUSION_CONFIGURATION_ERROR",
            message=message,
            http_status=422,
            retryable=False,
            details=details,
        )


class FusionConflictError(Agent10Error):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="FUSION_METADATA_CONFLICT",
            message=message,
            http_status=409,
            retryable=False,
            details=details,
        )


class FusionExecutionError(Agent10Error):
    def __init__(self, message: str, *, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            error_code="FUSION_EXECUTION_FAILED",
            message=message,
            http_status=503,
            retryable=True,
            details=details,
        )


class FusionTimeoutError(Agent10Error):
    def __init__(self, message: str = "Hybrid fusion execution timed out."):
        super().__init__(
            error_code="FUSION_TIMEOUT",
            message=message,
            http_status=504,
            retryable=True,
        )
