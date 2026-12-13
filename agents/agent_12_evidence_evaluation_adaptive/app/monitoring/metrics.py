"""Prometheus Metrics & Snapshot Recorder for Agent 12 Evidence Evaluation & Adaptive Retrieval."""
import threading
from typing import Any, Dict
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

_REGISTRY = CollectorRegistry(auto_describe=True)

EVALUATION_REQUESTS_TOTAL = Counter(
    "agent12_evaluation_requests_total",
    "Total evidence evaluation rounds processed by Agent 12",
    ["decision", "crag_label", "tenant_id"],
    registry=_REGISTRY,
)
ADAPTIVE_RETRIES_TOTAL = Counter(
    "agent12_adaptive_retries_total",
    "Total adaptive retrieval retry recommendations triggered by Agent 12",
    ["strategy"],
    registry=_REGISTRY,
)
CONTRADICTIONS_DETECTED_TOTAL = Counter(
    "agent12_contradictions_detected_total",
    "Total contradictions detected by Agent 12",
    ["severity"],
    registry=_REGISTRY,
)
ABSTENTIONS_TOTAL = Counter(
    "agent12_abstentions_total",
    "Total abstentions, escalations, and security blocks triggered by Agent 12",
    ["decision"],
    registry=_REGISTRY,
)
EVALUATION_LATENCY_SECONDS = Histogram(
    "agent12_evaluation_latency_seconds",
    "End-to-end Agent 12 evaluation pipeline latency in seconds",
    registry=_REGISTRY,
)


class EvaluationMetricsRecorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._summary: Dict[str, Any] = {
            "evaluations_total": 0,
            "pass_count": 0,
            "adaptive_retry_count": 0,
            "partial_count": 0,
            "abstain_count": 0,
            "escalate_count": 0,
            "security_block_count": 0,
            "contradictions_detected_total": 0,
        }

    def record(
        self,
        *,
        tenant_id: str,
        decision: str,
        crag_label: str,
        adaptive_strategy: str,
        contradiction_count: int,
        critical_contradictions: int,
        latency_ms: float,
    ) -> None:
        EVALUATION_REQUESTS_TOTAL.labels(decision=decision, crag_label=crag_label, tenant_id=tenant_id).inc()
        EVALUATION_LATENCY_SECONDS.observe(max(0.0, latency_ms / 1000.0))
        if decision in ("ADAPTIVE_RETRIEVE_MORE", "REFORMULATE_AND_RETRY"):
            ADAPTIVE_RETRIES_TOTAL.labels(strategy=adaptive_strategy).inc()
        if decision in ("ABSTAIN", "ESCALATE", "REJECT_UNAUTHORIZED"):
            ABSTENTIONS_TOTAL.labels(decision=decision).inc()
        if critical_contradictions > 0:
            CONTRADICTIONS_DETECTED_TOTAL.labels(severity="CRITICAL").inc(critical_contradictions)

        with self._lock:
            self._summary["evaluations_total"] += 1
            if decision == "PASS_TO_GENERATION":
                self._summary["pass_count"] += 1
            elif decision in ("ADAPTIVE_RETRIEVE_MORE", "REFORMULATE_AND_RETRY"):
                self._summary["adaptive_retry_count"] += 1
            elif decision == "PARTIAL_GENERATION":
                self._summary["partial_count"] += 1
            elif decision == "ABSTAIN":
                self._summary["abstain_count"] += 1
            elif decision == "ESCALATE":
                self._summary["escalate_count"] += 1
            elif decision == "REJECT_UNAUTHORIZED":
                self._summary["security_block_count"] += 1
            self._summary["contradictions_detected_total"] += contradiction_count

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._summary)

    @staticmethod
    def prometheus_payload() -> bytes:
        return generate_latest(_REGISTRY)


metrics_recorder = EvaluationMetricsRecorder()
