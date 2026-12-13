"""Stage 8: Deterministic Request ID & W3C Trace Context generation service."""
from typing import Optional
import uuid

from agents.agent_05_query_intake_validation.app.middleware.tracing import build_trace_context


class RequestIdService:
    """Generates unique request identifiers and propagates W3C trace contexts."""

    @staticmethod
    def generate_request_id() -> str:
        """Generates a canonical UUIDv4 request identifier."""
        return str(uuid.uuid4())

    @staticmethod
    def generate_or_propagate_trace(incoming_traceparent: Optional[str] = None) -> tuple[str, str, str]:
        """Extracts incoming W3C traceparent or mints a new trace context."""
        return build_trace_context(incoming_traceparent)
