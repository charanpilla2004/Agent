"""Prometheus Metrics & Evaluation Snapshot Recorder for Agent 9 Sparse Retrieval."""
import threading
from typing import Any, Dict, List
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

_REGISTRY = CollectorRegistry(auto_describe=True)

SPARSE_REQUESTS_TOTAL = Counter(
    "agent09_sparse_requests_total",
    "Total sparse retrieval requests handled by Agent 9",
    ["status", "tenant_id"],
    registry=_REGISTRY,
)
QUERY_PREP_LATENCY = Histogram(
    "agent09_query_processing_latency_seconds",
    "Lexical query preprocessing latency",
    registry=_REGISTRY,
)
SEARCH_LATENCY = Histogram(
    "agent09_search_latency_seconds",
    "BM25 sparse search execution latency",
    registry=_REGISTRY,
)
INDEX_LATENCY = Histogram(
    "agent09_indexing_latency_seconds",
    "BM25 document indexing latency",
    registry=_REGISTRY,
)
BM25_SCORE_HISTOGRAM = Histogram(
    "agent09_bm25_raw_score",
    "Raw Okapi BM25 score distribution",
    buckets=(0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0),
    registry=_REGISTRY,
)
EMPTY_RESULTS_TOTAL = Counter(
    "agent09_no_results_total",
    "Total sparse queries returning no candidates",
    ["tenant_id"],
    registry=_REGISTRY,
)
INDEX_FAILURES_TOTAL = Counter(
    "agent09_indexing_failures_total",
    "Total sparse indexing failures",
    ["tenant_id"],
    registry=_REGISTRY,
)
FAILURES_TOTAL = Counter(
    "agent09_failures_total",
    "Total search errors by error code",
    ["error_code"],
    registry=_REGISTRY,
)
CACHE_HITS_TOTAL = Counter(
    "agent09_cache_hits_total",
    "Cache hits inside Agent 9",
    registry=_REGISTRY,
)


class SparseMetricsRecorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._summary: Dict[str, Any] = {
            "requests_total": 0,
            "no_results_total": 0,
            "indexing_jobs_total": 0,
            "indexing_failures_total": 0,
            "chunks_indexed_total": 0,
            "cache_hits_total": 0,
            "failures_total": 0,
        }

    def record_retrieval(
        self,
        *,
        tenant_id: str,
        status: str,
        qp_ms: float,
        search_ms: float,
        final_count: int,
        bm25_scores: List[float],
    ) -> None:
        SPARSE_REQUESTS_TOTAL.labels(status=status, tenant_id=tenant_id).inc()
        QUERY_PREP_LATENCY.observe(max(0.0, qp_ms / 1000.0))
        SEARCH_LATENCY.observe(max(0.0, search_ms / 1000.0))
        for sc in bm25_scores:
            BM25_SCORE_HISTOGRAM.observe(max(0.0, float(sc)))
        with self._lock:
            self._summary["requests_total"] += 1
            if final_count == 0 and status == "NO_RESULTS":
                EMPTY_RESULTS_TOTAL.labels(tenant_id=tenant_id).inc()
                self._summary["no_results_total"] += 1

    def record_indexing(
        self,
        *,
        tenant_id: str,
        status: str,
        latency_ms: float,
        chunks_count: int,
        failed: bool,
    ) -> None:
        INDEX_LATENCY.observe(max(0.0, latency_ms / 1000.0))
        with self._lock:
            self._summary["indexing_jobs_total"] += 1
            self._summary["chunks_indexed_total"] += chunks_count
            if failed or status == "FAILED":
                INDEX_FAILURES_TOTAL.labels(tenant_id=tenant_id).inc()
                self._summary["indexing_failures_total"] += 1

    def record_cache_hit(self) -> None:
        CACHE_HITS_TOTAL.inc()
        with self._lock:
            self._summary["cache_hits_total"] += 1

    def record_failure(self, error_code: str) -> None:
        FAILURES_TOTAL.labels(error_code=error_code).inc()
        with self._lock:
            self._summary["failures_total"] += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._summary)

    @staticmethod
    def render_prometheus() -> bytes:
        return generate_latest(_REGISTRY)


metrics_recorder = SparseMetricsRecorder()
