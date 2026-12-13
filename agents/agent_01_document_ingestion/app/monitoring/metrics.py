"""Prometheus metrics telemetry for Agent 1 with graceful fallback."""
try:
    from prometheus_client import Counter, Gauge, Histogram
except ImportError:
    # Lightweight dummy metrics fallback when prometheus_client is not installed
    class DummyMetric:
        def __init__(self, *args, **kwargs):
            pass
        def labels(self, *args, **kwargs):
            return self
        def inc(self, amount=1):
            pass
        def dec(self, amount=1):
            pass
        def set(self, value):
            pass
        def observe(self, value):
            pass

    Counter = Gauge = Histogram = DummyMetric


# Metrics definitions
DOCUMENTS_INGESTED_TOTAL = Counter(
    "rag_ingestion_documents_total",
    "Total number of documents received for ingestion",
    ["status", "tenant_id", "mime_type"],
)

PAGES_PROCESSED_TOTAL = Counter(
    "rag_ingestion_pages_total",
    "Total number of individual document pages processed",
    ["classification", "pipeline"],
)

INGESTION_DURATION_SECONDS = Histogram(
    "rag_ingestion_duration_seconds",
    "Time taken to ingest and extract a document",
    ["pipeline_type"],
    buckets=(1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0),
)

EXTRACTION_ERRORS_TOTAL = Counter(
    "rag_ingestion_errors_total",
    "Total ingestion errors encountered",
    ["stage", "error_type"],
)

OCR_CONFIDENCE_SCORE = Histogram(
    "rag_ingestion_ocr_confidence",
    "Distribution of OCR character confidence scores",
    buckets=(0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
)

ACTIVE_INGESTION_JOBS = Gauge(
    "rag_ingestion_active_jobs",
    "Current number of documents undergoing processing",
)
