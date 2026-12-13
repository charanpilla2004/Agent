"""Domain exceptions for Agent 8 mapped safely to standardized statuses & HTTP codes."""
from typing import Any, Dict, Optional

from agents.agent_08_dense_retrieval.app.core.constants import RetrievalStatus


class Agent8Error(Exception):
    def __init__(
        self,
        *,
        status_code_enum: RetrievalStatus,
        message: str,
        http_status: int = 400,
        retryable: bool = False,
        details: Optional[Dict[str, Any]] = None,
    ):
        self.status_code_enum = status_code_enum
        self.message = message
        self.http_status = http_status
        self.retryable = retryable
        self.details = details or {}
        super().__init__(message)


class DenseValidationError(Agent8Error):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            status_code_enum=RetrievalStatus.VALIDATION_ERROR,
            message=message,
            http_status=422,
            retryable=False,
            details=details,
        )


class DenseAccessDeniedError(Agent8Error):
    def __init__(self, message: str = "Tenant or ACL authorization failed."):
        super().__init__(
            status_code_enum=RetrievalStatus.ACCESS_DENIED,
            message=message,
            http_status=403,
            retryable=False,
        )


class DenseConfigurationError(Agent8Error):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            status_code_enum=RetrievalStatus.CONFIGURATION_ERROR,
            message=message,
            http_status=500,
            retryable=False,
            details=details,
        )


class CollectionNotFoundError(Agent8Error):
    def __init__(self, collection_name: str):
        super().__init__(
            status_code_enum=RetrievalStatus.COLLECTION_NOT_FOUND,
            message=f"Configured vector collection '{collection_name}' was not found.",
            http_status=404,
            retryable=False,
        )


class EmbeddingGenerationError(Agent8Error):
    def __init__(self, message: str, retryable: bool = True):
        super().__init__(
            status_code_enum=RetrievalStatus.EMBEDDING_FAILED,
            message=message,
            http_status=503 if retryable else 422,
            retryable=retryable,
        )


class VectorSearchUnavailableError(Agent8Error):
    def __init__(self, message: str, *, timed_out: bool = False):
        super().__init__(
            status_code_enum=RetrievalStatus.TIMEOUT if timed_out else RetrievalStatus.RETRIEVAL_FAILED,
            message=message,
            http_status=504 if timed_out else 503,
            retryable=True,
        )
