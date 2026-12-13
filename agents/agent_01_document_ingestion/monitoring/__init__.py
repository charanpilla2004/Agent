"""Monitoring and observability package."""
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import (
    correlation_id_ctx,
    logger,
    setup_logger,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.metrics import (
    ACTIVE_INGESTION_JOBS,
    DOCUMENTS_INGESTED_TOTAL,
    EXTRACTION_ERRORS_TOTAL,
    INGESTION_DURATION_SECONDS,
    OCR_CONFIDENCE_SCORE,
    PAGES_PROCESSED_TOTAL,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.quality_monitor import (
    QualityMonitor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.tracing import (
    set_correlation_id,
    trace_span,
)

__all__ = [
    "logger",
    "setup_logger",
    "correlation_id_ctx",
    "DOCUMENTS_INGESTED_TOTAL",
    "PAGES_PROCESSED_TOTAL",
    "INGESTION_DURATION_SECONDS",
    "EXTRACTION_ERRORS_TOTAL",
    "OCR_CONFIDENCE_SCORE",
    "ACTIVE_INGESTION_JOBS",
    "trace_span",
    "set_correlation_id",
    "QualityMonitor",
]

