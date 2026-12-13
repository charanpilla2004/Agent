"""Distributed Tracing & LangSmith Observability Integration for Multi-Agent Workflows."""
import functools
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Generator, Optional

# Auto-load LangSmith configuration from .env
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
except Exception:
    pass

# Ensure standard LangSmith / LangChain environment variables are set
_ls_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
if _ls_key:
    os.environ["LANGSMITH_API_KEY"] = _ls_key
    os.environ["LANGCHAIN_API_KEY"] = _ls_key
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", os.getenv("LANGCHAIN_PROJECT") or "multi-agent-rag-platform")
    os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGSMITH_PROJECT") or "multi-agent-rag-platform")
    os.environ.setdefault("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    os.environ.setdefault("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")

from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import (
    correlation_id_ctx,
    logger,
)

# Safe LangSmith traceable decorator initialization
try:
    from langsmith import traceable as ls_traceable
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False
    ls_traceable = None


def trace_agent(name: str, run_type: str = "chain", tags: Optional[list[str]] = None):
    """Decorator for tracing agent workflows, steps, and LLM calls in LangSmith and system logs."""
    def decorator(func: Callable) -> Callable:
        if LANGSMITH_AVAILABLE and os.getenv("LANGSMITH_API_KEY"):
            try:
                return ls_traceable(
                    name=name,
                    run_type=run_type,
                    tags=tags or ["multi-agent-rag"],
                    project_name=os.getenv("LANGSMITH_PROJECT", "multi-agent-rag-platform"),
                )(func)
            except Exception:
                pass

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            logger.debug("[LANGSMITH TRACE START] %s (run_type=%s)", name, run_type)
            try:
                res = func(*args, **kwargs)
                duration = (time.perf_counter() - t0) * 1000
                logger.info("[LANGSMITH TRACE END] %s finished in %.2fms", name, duration)
                return res
            except Exception as exc:
                duration = (time.perf_counter() - t0) * 1000
                logger.error("[LANGSMITH TRACE ERROR] %s failed in %.2fms: %s", name, duration, exc)
                raise

        return wrapper
    return decorator


@contextmanager
def trace_span(span_name: str, attributes: dict | None = None) -> Generator[str, None, None]:
    """Context manager for tracing operations and logging latency with LangSmith correlation."""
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

