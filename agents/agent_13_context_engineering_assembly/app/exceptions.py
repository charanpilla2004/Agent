"""Typed Domain Exceptions for Agent 13 Context Engineering & Assembly."""
from typing import Any, Dict, Optional


class Agent13Error(Exception):
    http_status: int = 400
    error_code: str = "AGENT_13_ERROR"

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


class Agent13ValidationError(Agent13Error):
    http_status = 422
    error_code = "INVALID_INPUT"


class Agent13AuthorizationError(Agent13Error):
    http_status = 403
    error_code = "SECURITY_REJECTED"


class Agent13DatabaseError(Agent13Error):
    http_status = 503
    error_code = "DATABASE_UNAVAILABLE"


class Agent13VectorStoreError(Agent13Error):
    http_status = 503
    error_code = "VECTOR_STORE_UNAVAILABLE"


class Agent13TokenizerError(Agent13Error):
    http_status = 500
    error_code = "TOKENIZER_ERROR"


class Agent13CompressionError(Agent13Error):
    http_status = 500
    error_code = "COMPRESSION_ERROR"


class Agent13ContextOverflowError(Agent13Error):
    http_status = 413
    error_code = "CONTEXT_OVERFLOW"


class Agent13TimeoutError(Agent13Error):
    http_status = 504
    error_code = "PROCESSING_TIMEOUT"
