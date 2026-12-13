"""Structured logging system with correlation IDs."""
import contextvars
import logging
import sys
from typing import Any

correlation_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "correlation_id", default="system"
)


class StructuredFormatter(logging.Formatter):
    """Formats log records into standard human or machine-friendly log entries."""

    def format(self, record: logging.LogRecord) -> str:
        record.correlation_id = correlation_id_ctx.get()
        return super().format(record)


def setup_logger(name: str = "document_ingestion", level: int = logging.INFO) -> logging.Logger:
    """Configures and returns a structured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler(sys.stdout)
        fmt = "%(asctime)s | %(levelname)-8s | [%(correlation_id)s] | %(name)s:%(funcName)s:%(lineno)d - %(message)s"
        formatter = StructuredFormatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger


logger = setup_logger()

