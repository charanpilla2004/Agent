"""Prometheus Metrics & Snapshot Recorder for Agent 11 Cross-Encoder Reranking."""
import threading
from typing import Any, Dict
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

_REGISTRY = CollectorRegistry(auto_describe=True)

RERANK_REQUESTS_TOTAL = Counter(
    "agent11_rerank_requests_total",
    "Total Cross-Encoder reranking requests handled by Agent 11",
    ["status", "model_id", "tenant_id"],
    registry=_REGISTRY,
)
INFERENCE_LATENCY_SECONDS = Histogram(
    "agent11_inference_latency_seconds",
    "Cross-Encoder model batch inference latency in seconds",
    registry=_REGISTRY,
)
TOTAL_LATENCY_SECONDS = Histogram(
    "agent11_reranking_latency_seconds",
    "End-to-end Agent 11 reranking pipeline latency in seconds",
    registry=_REGISTRY,
)
FALLBACK_TOTAL = Counter(
    "agent11_fallback_total",
    "Total fallback activations in Agent 11",
    ["model_id"],
    registry=_REGISTRY,
)
CACHE_HITS_TOTAL = Counter(
    "agent11_cache_hits_total",
    "Total candidate score cache hits in Agent 11",
    registry=_REGISTRY,
)
FILTERED_CANDIDATES_TOTAL = Counter(
    "agent11_threshold_filtered_candidates_total",
    "Total candidates filtered by relevance thresholds",
    registry=_REGISTRY,
)


class RerankMetricsRecorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._summary: Dict[str, Any] = {
            "requests_total": 0,
            "reranked_candidates_total": 0,
            "selected_candidates_total": 0,
            "filtered_candidates_total": 0,
            "fallback_count": 0,
            "cache_hits_total": 0,
        }

    def record(
        self,
        *,
        tenant_id: str,
        status: str,
        model_id: str,
        inference_ms: float,
        total_ms: float,
        reranked_count: int,
        filtered_count: int,
        selected_count: int,
        cache_hits: int,
        fallback_used: bool,
    ) -> None:
        RERANK_REQUESTS_TOTAL.labels(status=status, model_id=model_id, tenant_id=tenant_id).inc()
        INFERENCE_LATENCY_SECONDS.observe(max(0.0, inference_ms / 1000.0))
        TOTAL_LATENCY_SECONDS.observe(max(0.0, total_ms / 1000.0))
        if cache_hits > 0:
            CACHE_HITS_TOTAL.inc(cache_hits)
        if filtered_count > 0:
            FILTERED_CANDIDATES_TOTAL.inc(filtered_count)
        if fallback_used:
            FALLBACK_TOTAL.labels(model_id=model_id).inc()

        with self._lock:
            self._summary["requests_total"] += 1
            self._summary["reranked_candidates_total"] += reranked_count
            self._summary["selected_candidates_total"] += selected_count
            self._summary["filtered_candidates_total"] += filtered_count
            self._summary["cache_hits_total"] += cache_hits
            if fallback_used:
                self._summary["fallback_count"] += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._summary)

    @staticmethod
    def render_prometheus() -> bytes:
        return generate_latest(_REGISTRY)


metrics_recorder = RerankMetricsRecorder()
