"""OpenTelemetry Distributed Tracing Utilities for Agent 14."""
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional
import uuid

try:
    from opentelemetry import trace as otel_trace
    _TRACER = otel_trace.get_tracer("agent_14_grounded_answer_generation")
except Exception:
    _TRACER = None


def resolve_trace_id(incoming: Optional[str]) -> str:
    if incoming and str(incoming).strip():
        return str(incoming).strip()
    return f"trace-{uuid.uuid4().hex}"


@contextmanager
def start_otel_span(span_name: str, *, attributes: Optional[Dict[str, Any]] = None) -> Iterator[Any]:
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
