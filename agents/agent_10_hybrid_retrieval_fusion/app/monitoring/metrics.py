"""Prometheus Metrics & Snapshot Recorder for Agent 10 Hybrid Retrieval & Fusion."""
import threading
from typing import Any, Dict
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

_REGISTRY = CollectorRegistry(auto_describe=True)

FUSION_LATENCY_SECONDS = Histogram(
    "agent10_fusion_latency_seconds",
    "Hybrid retrieval fusion execution latency in seconds",
    registry=_REGISTRY,
)
FUSION_REQUESTS_TOTAL = Counter(
    "agent10_fusion_requests_total",
    "Total hybrid fusion requests by status and algorithm",
    ["status", "algorithm", "tenant_id"],
    registry=_REGISTRY,
)
DENSE_ONLY_TOTAL = Counter(
    "agent10_dense_only_candidates_total",
    "Total unique dense-only candidates seen",
    registry=_REGISTRY,
)
SPARSE_ONLY_TOTAL = Counter(
    "agent10_sparse_only_candidates_total",
    "Total unique sparse-only candidates seen",
    registry=_REGISTRY,
)
OVERLAP_TOTAL = Counter(
    "agent10_overlap_candidates_total",
    "Total candidates retrieved by both dense and sparse",
    registry=_REGISTRY,
)
DUPLICATES_TOTAL = Counter(
    "agent10_duplicate_records_merged_total",
    "Total duplicate chunk occurrences merged",
    registry=_REGISTRY,
)
EMPTY_RESULTS_TOTAL = Counter(
    "agent10_empty_results_total",
    "Total hybrid fusion invocations yielding zero candidates",
    registry=_REGISTRY,
)
INVALID_RECORDS_TOTAL = Counter(
    "agent10_invalid_records_rejected_total",
    "Total invalid/malformed candidate records rejected",
    registry=_REGISTRY,
)
PARTIAL_RETRIEVAL_TOTAL = Counter(
    "agent10_partial_retrieval_total",
    "Total requests executed under partial retriever degradation",
    registry=_REGISTRY,
)
CANDIDATE_COUNT_HIST = Histogram(
    "agent10_final_candidate_count",
    "Distribution of final candidate counts emitted by Agent 10",
    buckets=(0, 1, 5, 10, 20, 30, 50, 100),
    registry=_REGISTRY,
)


class FusionMetricsRecorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._summary: Dict[str, Any] = {
            "requests_total": 0,
            "partial_results_total": 0,
            "empty_results_total": 0,
            "invalid_records_rejected": 0,
            "dense_only_candidates": 0,
            "sparse_only_candidates": 0,
            "overlap_candidates": 0,
            "duplicates_merged": 0,
            "cache_hits": 0,
        }

    def record(
        self,
        *,
        tenant_id: str,
        status: str,
        algorithm: str,
        latency_ms: float,
        dense_only: int,
        sparse_only: int,
        overlap: int,
        duplicates: int,
        final_count: int,
        invalid_rejected: int,
        partial: bool,
    ) -> None:
        FUSION_LATENCY_SECONDS.observe(max(0.0, latency_ms / 1000.0))
        FUSION_REQUESTS_TOTAL.labels(status=status, algorithm=algorithm, tenant_id=tenant_id).inc()
        DENSE_ONLY_TOTAL.inc(max(0, dense_only))
        SPARSE_ONLY_TOTAL.inc(max(0, sparse_only))
        OVERLAP_TOTAL.inc(max(0, overlap))
        DUPLICATES_TOTAL.inc(max(0, duplicates))
        CANDIDATE_COUNT_HIST.observe(max(0, final_count))
        if invalid_rejected > 0:
            INVALID_RECORDS_TOTAL.inc(invalid_rejected)
        if final_count == 0 and status == "no_results":
            EMPTY_RESULTS_TOTAL.inc()
        if partial:
            PARTIAL_RETRIEVAL_TOTAL.inc()

        with self._lock:
            self._summary["requests_total"] += 1
            self._summary["dense_only_candidates"] += dense_only
            self._summary["sparse_only_candidates"] += sparse_only
            self._summary["overlap_candidates"] += overlap
            self._summary["duplicates_merged"] += duplicates
            self._summary["invalid_records_rejected"] += invalid_rejected
            if partial:
                self._summary["partial_results_total"] += 1
            if final_count == 0 and status == "no_results":
                self._summary["empty_results_total"] += 1

    def record_cache_hit(self) -> None:
        with self._lock:
            self._summary["cache_hits"] += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._summary)

    @staticmethod
    def render_prometheus() -> bytes:
        return generate_latest(_REGISTRY)


metrics_recorder = FusionMetricsRecorder()
