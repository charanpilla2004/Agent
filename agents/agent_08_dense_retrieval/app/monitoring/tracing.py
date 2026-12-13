"""OpenTelemetry Tracing Utilities with Trace Context Propagation for Agent 8."""
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional
import uuid

try:
    from opentelemetry import trace as otel_trace
    _TRACER = otel_trace.get_tracer("agent_08_dense_retrieval")
except Exception:
    otel_trace = None
    _TRACER = None


def resolve_trace_id(incoming_trace_id: Optional[str]) -> str:
    """Preserves upstream trace_id without generating an orphaned trace when present."""
    if incoming_trace_id and str(incoming_trace_id).strip():
        return str(incoming_trace_id).strip()
    return f"trace-{uuid.uuid4().hex}"


@contextmanager
def start_otel_span(
    span_name: str,
    *,
    attributes: Optional[Dict[str, Any]] = None,
) -> Iterator[Any]:
    """Starts an OpenTelemetry span when SDK is initialized, or cleanly no-ops."""
    if _TRACER is None:
        yield None
        return

    with _TRACER.start_as_current_span(span_name) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    try:
                        span.set_attribute(k, v if isinstance(v, (bool, int, float, str)) else str(v))
                    except Exception:
                        pass
        yield span
