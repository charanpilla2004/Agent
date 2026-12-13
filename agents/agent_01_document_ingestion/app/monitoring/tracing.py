"""Distributed Tracing & LangSmith Observability Integration for Agent 01 Ingestion."""
import functools
import os
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Generator, Optional

try:
    from langsmith import traceable as ls_traceable
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False
    ls_traceable = None

from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import (
    correlation_id_ctx,
    logger,
)


def trace_agent(name: str, run_type: str = "chain", tags: Optional[list[str]] = None):
    """Decorator for tracing agent steps in LangSmith and logs."""
    def decorator(func: Callable) -> Callable:
        if LANGSMITH_AVAILABLE and os.getenv("LANGSMITH_API_KEY"):
            try:
                return ls_traceable(
                    name=name,
                    run_type=run_type,
                    tags=tags or ["agent-01-ingestion"],
                    project_name=os.getenv("LANGSMITH_PROJECT", "multi-agent-rag-platform"),
                )(func)
            except Exception:
                pass

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                res = func(*args, **kwargs)
                return res
            except Exception as exc:
                raise

        return wrapper
    return decorator


@contextmanager
def trace_span(span_name: str, attributes: dict | None = None) -> Generator[str, None, None]:
    """Context manager for tracing operations and logging latency."""
    span_id = str(uuid.uuid4())[:8]
    start_time = time.perf_counter()
    attr_str = f" {attributes}" if attributes else ""
    logger.debug("[SPAN START] %s (id=%s)%s", span_name, span_id, attr_str)
    try:
        yield span_id
    finally:
        duration_ms = (time.perf_counter() - start_time) * 1000
        logger.info("[SPAN END] %s (id=%s) finished in %.2fms", span_name, span_id, duration_ms)


def set_correlation_id(corr_id: str | None = None) -> str:
    """Sets correlation id in the async context."""
    cid = corr_id or f"req-{uuid.uuid4().hex[:12]}"
    correlation_id_ctx.set(cid)
    return cid

