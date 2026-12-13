"""OpenTelemetry tracing and W3C Trace Context propagation for Agent 05."""
from contextlib import contextmanager
import re
from typing import Generator, Optional
import uuid

from agents.agent_05_query_intake_validation.app.core.config import settings

_W3C_TRACEPARENT_RE = re.compile(
    r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$"
)

try:
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider

    _provider = otel_trace.get_tracer_provider()
    if isinstance(_provider, otel_trace.ProxyTracerProvider):
        otel_trace.set_tracer_provider(
            TracerProvider(resource=Resource.create({"service.name": settings.OTEL_SERVICE_NAME}))
        )
    _tracer = otel_trace.get_tracer(settings.OTEL_SERVICE_NAME)
    OTEL_AVAILABLE = True
except Exception:
    _tracer = None
    OTEL_AVAILABLE = False


def parse_w3c_traceparent(traceparent: Optional[str]) -> Optional[tuple[str, str, str]]:
    """Parses a W3C traceparent header, rejecting all-zero trace/span IDs."""
    if not traceparent:
        return None
    match = _W3C_TRACEPARENT_RE.match(traceparent.strip().lower())
    if not match:
        return None
    version, trace_id, parent_span_id, flags = match.groups()
    if version == "ff" or trace_id == "0" * 32 or parent_span_id == "0" * 16:
        return None
    return trace_id, parent_span_id, flags


def build_trace_context(incoming_traceparent: Optional[str] = None) -> tuple[str, str, str]:
    """Extracts upstream W3C trace_id or generates a fresh W3C-compliant trace context.

    Returns:
        (trace_id_32hex, span_id_16hex, traceparent_header)
    """
    parsed = parse_w3c_traceparent(incoming_traceparent)
    if parsed:
        trace_id, _, flags = parsed
    else:
        trace_id = uuid.uuid4().hex
        flags = "01"

    span_id = uuid.uuid4().hex[:16]
    traceparent = f"00-{trace_id}-{span_id}-{flags}"
    return trace_id, span_id, traceparent


@contextmanager
def start_otel_span(name: str, attributes: Optional[dict] = None) -> Generator[None, None, None]:
    """Starts an OpenTelemetry span if SDK is active, without emitting sensitive payloads."""
    if OTEL_AVAILABLE and _tracer is not None:
        with _tracer.start_as_current_span(name, attributes=attributes or {}):
            yield
    else:
        yield
