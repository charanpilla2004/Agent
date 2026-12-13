"""Prometheus Metrics & Snapshot Recorder for Agent 14 Grounded Answer Generation."""
import threading
from typing import Any, Dict
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

_REGISTRY = CollectorRegistry(auto_describe=True)

GEN_REQUESTS_TOTAL = Counter(
    "agent14_generation_requests_total",
    "Total generation requests processed by Agent 14",
    ["status", "provider", "tenant_id"],
    registry=_REGISTRY,
)
GEN_RETRIES_TOTAL = Counter(
    "agent14_provider_retries_total",
    "Total transient provider retries in Agent 14",
    ["provider"],
    registry=_REGISTRY,
)
GEN_FALLBACKS_TOTAL = Counter(
    "agent14_provider_fallbacks_total",
    "Total provider fallback activations in Agent 14",
    ["from_provider", "to_provider"],
    registry=_REGISTRY,
)
GROUNDING_FAILURES_TOTAL = Counter(
    "agent14_grounding_validation_failures_total",
    "Total claims or answers rejected by grounding validation",
    registry=_REGISTRY,
)
CITATION_FAILURES_TOTAL = Counter(
    "agent14_citation_validation_failures_total",
    "Total invalid or unentailed citation references caught",
    registry=_REGISTRY,
)
STREAM_INTERRUPTIONS_TOTAL = Counter(
    "agent14_stream_interruptions_total",
    "Total cancelled or interrupted SSE streams",
    registry=_REGISTRY,
)
GEN_LATENCY_SECONDS = Histogram(
    "agent14_generation_latency_seconds",
    "End-to-end Agent 14 generation latency in seconds",
    registry=_REGISTRY,
)


class GenerationMetricsRecorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._summary: Dict[str, Any] = {
            "requests_total": 0,
            "answered_count": 0,
            "partial_count": 0,
            "abstained_count": 0,
            "failed_count": 0,
            "retries_total": 0,
            "fallbacks_total": 0,
            "grounding_failures_total": 0,
            "citation_failures_total": 0,
            "stream_interruptions_total": 0,
        }

    def record(
        self,
        *,
        tenant_id: str,
        provider: str,
        status: str,
        retries: int,
        fallback_used: bool,
        grounding_failed: bool,
        citation_failed: bool,
        latency_ms: float,
    ) -> None:
        GEN_REQUESTS_TOTAL.labels(status=status, provider=provider, tenant_id=tenant_id).inc()
        GEN_LATENCY_SECONDS.observe(max(0.0, latency_ms / 1000.0))
        if retries > 0:
            GEN_RETRIES_TOTAL.labels(provider=provider).inc(retries)
        if grounding_failed:
            GROUNDING_FAILURES_TOTAL.inc()
        if citation_failed:
            CITATION_FAILURES_TOTAL.inc()

        with self._lock:
            self._summary["requests_total"] += 1
            if status == "ANSWERED":
                self._summary["answered_count"] += 1
            elif status == "PARTIALLY_ANSWERED":
                self._summary["partial_count"] += 1
            elif status in ("INSUFFICIENT_EVIDENCE", "CONFLICTED"):
                self._summary["abstained_count"] += 1
            elif status == "GENERATION_FAILED":
                self._summary["failed_count"] += 1
            self._summary["retries_total"] += retries
            if fallback_used:
                self._summary["fallbacks_total"] += 1
            if grounding_failed:
                self._summary["grounding_failures_total"] += 1
            if citation_failed:
                self._summary["citation_failures_total"] += 1

    def record_fallback_hop(self, from_provider: str, to_provider: str) -> None:
        GEN_FALLBACKS_TOTAL.labels(from_provider=from_provider, to_provider=to_provider).inc()

    def record_stream_interruption(self) -> None:
        STREAM_INTERRUPTIONS_TOTAL.inc()
        with self._lock:
            self._summary["stream_interruptions_total"] += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._summary)

    @staticmethod
    def prometheus_payload() -> bytes:
        return generate_latest(_REGISTRY)


metrics_recorder = GenerationMetricsRecorder()
