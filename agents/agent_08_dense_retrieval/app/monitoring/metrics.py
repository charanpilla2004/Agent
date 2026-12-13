"""Prometheus Metrics & Snapshot Helpers for Agent 8 Dense Retrieval."""
import threading
from typing import Any, Dict
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

# Isolated collector registry avoids duplicate registration during test reloads
_REGISTRY = CollectorRegistry(auto_describe=True)

RETRIEVAL_REQUESTS_TOTAL = Counter(
    "agent08_retrieval_requests_total",
    "Total dense retrieval requests handled by Agent 8",
    ["status", "tenant_id"],
    registry=_REGISTRY,
)
EMBEDDING_LATENCY_SECONDS = Histogram(
    "agent08_embedding_latency_seconds",
    "Query embedding latency in seconds",
    registry=_REGISTRY,
)
SEARCH_LATENCY_SECONDS = Histogram(
    "agent08_vector_search_latency_seconds",
    "Vector database dense search latency in seconds",
    registry=_REGISTRY,
)
TOTAL_LATENCY_SECONDS = Histogram(
    "agent08_total_latency_seconds",
    "End-to-end Agent 8 retrieval latency in seconds",
    registry=_REGISTRY,
)
RESULT_COUNT_HISTOGRAM = Histogram(
    "agent08_retrieved_candidates_count",
    "Number of final candidates returned by Agent 8",
    buckets=(0, 1, 3, 5, 10, 20, 50, 100),
    registry=_REGISTRY,
)
EMPTY_RESULTS_TOTAL = Counter(
    "agent08_empty_results_total",
    "Total dense retrieval requests yielding zero candidates",
    ["tenant_id"],
    registry=_REGISTRY,
)
CACHE_HITS_TOTAL = Counter(
    "agent08_cache_hits_total",
    "Cache hits inside Agent 8",
    ["cache_type"],
    registry=_REGISTRY,
)
RETRIES_TOTAL = Counter(
    "agent08_retries_total",
    "Retry executions triggered inside Agent 8",
    ["stage"],
    registry=_REGISTRY,
)
FAILURES_TOTAL = Counter(
    "agent08_failures_total",
    "Errors encountered inside Agent 8",
    ["error_type"],
    registry=_REGISTRY,
)


class MetricsRecorder:
    """Thread-safe counters + Prometheus recording wrapper."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._summary: Dict[str, Any] = {
            "requests_total": 0,
            "empty_results_total": 0,
            "cache_hits_embedding": 0,
            "cache_hits_search": 0,
            "retries_total": 0,
            "failures_total": 0,
        }

    def record_request(
        self,
        *,
        tenant_id: str,
        status: str,
        embedding_ms: float,
        search_ms: float,
        total_ms: float,
        final_count: int,
    ) -> None:
        RETRIEVAL_REQUESTS_TOTAL.labels(status=status, tenant_id=tenant_id).inc()
        EMBEDDING_LATENCY_SECONDS.observe(max(0.0, embedding_ms / 1000.0))
        SEARCH_LATENCY_SECONDS.observe(max(0.0, search_ms / 1000.0))
        TOTAL_LATENCY_SECONDS.observe(max(0.0, total_ms / 1000.0))
        RESULT_COUNT_HISTOGRAM.observe(max(0, final_count))
        with self._lock:
            self._summary["requests_total"] += 1
            if final_count == 0 and status in {"NO_RESULTS", "SUCCESS"}:
                EMPTY_RESULTS_TOTAL.labels(tenant_id=tenant_id).inc()
                self._summary["empty_results_total"] += 1

    def record_cache_hit(self, cache_type: str, count: int = 1) -> None:
        if count <= 0:
            return
        CACHE_HITS_TOTAL.labels(cache_type=cache_type).inc(count)
        with self._lock:
            key = f"cache_hits_{cache_type}"
            self._summary[key] = self._summary.get(key, 0) + count

    def record_retry(self, stage: str) -> None:
        RETRIES_TOTAL.labels(stage=stage).inc()
        with self._lock:
            self._summary["retries_total"] += 1

    def record_failure(self, error_type: str) -> None:
        FAILURES_TOTAL.labels(error_type=error_type).inc()
        with self._lock:
            self._summary["failures_total"] += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._summary)

    @staticmethod
    def render_prometheus() -> bytes:
        return generate_latest(_REGISTRY)


metrics_recorder = MetricsRecorder()
