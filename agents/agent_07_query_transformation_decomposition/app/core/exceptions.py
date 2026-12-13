"""Domain exceptions for Agent 7 preserving safe client error contracts."""
from typing import Any, Dict, Optional


class Agent7Error(Exception):
    """Base exception for Agent 7 with safe HTTP status and error code."""

    def __init__(
        self,
        code: str,
        message: str,
        http_status: int = 400,
        details: Optional[Dict[str, Any]] = None,
    ):
        self.code = code
        self.message = message
        self.http_status = http_status
        self.details = details or {}
        super().__init__(message)


class Agent7ValidationError(Agent7Error):
    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(code=code, message=message, http_status=422, details=details)


class Agent7AuthorizationError(Agent7Error):
    def __init__(self, code: str = "FORBIDDEN", message: str = "Access denied."):
        super().__init__(code=code, message=message, http_status=403)


class Agent7NotFoundError(Agent7Error):
    def __init__(self, code: str = "NOT_FOUND", message: str = "Requested resource not found."):
        super().__init__(code=code, message=message, http_status=404)


class Agent7TransformationError(Agent7Error):
    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(code=code, message=message, http_status=500, details=details)
