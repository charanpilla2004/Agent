"""Privacy-preserving structured logging and OTel span tracing for Agent 7."""
import hashlib
import logging
from contextlib import contextmanager
from typing import Any, Dict, Optional

from agents.agent_05_query_intake_validation.app.middleware.tracing import start_otel_span

logger = logging.getLogger("agent_07_query_transformation")


def hash_identifier(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


@contextmanager
def trace_agent7_stage(stage_name: str, attributes: Optional[Dict[str, Any]] = None):
    with start_otel_span(f"agent_07.{stage_name}", attributes=attributes or {}):
        yield
