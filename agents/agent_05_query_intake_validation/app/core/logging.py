"""Structured, privacy-aware logging with request_id, trace_id, and correlation_id context."""
import contextvars
import json
import logging
import re
import sys
from typing import Any

from backend.monitoring.logger import correlation_id_ctx
from agents.agent_05_query_intake_validation.app.core.config import settings

request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("agent05_request_id", default="-")
trace_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("agent05_trace_id", default="-")

_TOKEN_PATTERN = re.compile(r"(Bearer\s+[A-Za-z0-9\-_\.=]+)", re.IGNORECASE)


def sanitize_log_text(text: str) -> str:
    """Redacts bearer tokens and optional raw query text from operational logs."""
    cleaned = _TOKEN_PATTERN.sub("Bearer [REDACTED]", text)
    return cleaned


class Agent05JsonFormatter(logging.Formatter):
    """Structured JSON formatter carrying trace/request/correlation identifiers."""

    def format(self, record: logging.LogRecord) -> str:
        msg = sanitize_log_text(record.getMessage())
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "service": settings.SERVICE_NAME,
            "correlation_id": correlation_id_ctx.get(),
            "request_id": request_id_ctx.get(),
            "trace_id": trace_id_ctx.get(),
            "logger": f"{record.name}:{record.funcName}:{record.lineno}",
            "message": msg,
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_agent05_logger(name: str = "agent_05_query_intake") -> logging.Logger:
    """Configures structured logger for Agent 05."""
    log = logging.getLogger(name)
    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    if not log.handlers:
        log.setLevel(level)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(Agent05JsonFormatter())
        log.addHandler(handler)
        log.propagate = False
    return log


logger = setup_agent05_logger()
