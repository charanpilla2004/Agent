"""Prometheus Metrics & Runtime Recorder for Agent 13 Context Engineering & Assembly."""
import threading
from typing import Any, Dict
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

_REGISTRY = CollectorRegistry(auto_describe=True)

CONTEXT_PACKAGES_TOTAL = Counter(
    "agent13_context_packages_total",
    "Total context packages assembled by Agent 13",
    ["status", "tenant_id"],
    registry=_REGISTRY,
)
SECURITY_VIOLATIONS_TOTAL = Counter(
    "agent13_security_violations_total",
    "Total cross-tenant or unauthorized access blocks in Agent 13",
    registry=_REGISTRY,
)
BUDGET_UTILIZATION_RATIO = Histogram(
    "agent13_budget_utilization_ratio",
    "Allocated evidence tokens / available token budget ratio",
    registry=_REGISTRY,
)
ASSEMBLY_LATENCY_SECONDS = Histogram(
    "agent13_assembly_latency_seconds",
    "End-to-end Agent 13 context assembly latency in seconds",
    registry=_REGISTRY,
)


class ContextMetricsRecorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._summary: Dict[str, Any] = {
            "packages_total": 0,
            "ready_count": 0,
            "overflow_count": 0,
            "security_rejected_count": 0,
            "total_deduplicated": 0,
            "total_compressed": 0,
        }

    def record(
        self,
        *,
        tenant_id: str,
        status: str,
        deduplicated: int,
        compressed: int,
        utilization: float,
        security_violations: int,
        latency_ms: float,
    ) -> None:
        CONTEXT_PACKAGES_TOTAL.labels(status=status, tenant_id=tenant_id).inc()
        BUDGET_UTILIZATION_RATIO.observe(max(0.0, min(1.0, utilization)))
        ASSEMBLY_LATENCY_SECONDS.observe(max(0.0, latency_ms / 1000.0))
        if security_violations > 0:
            SECURITY_VIOLATIONS_TOTAL.inc(security_violations)

        with self._lock:
            self._summary["packages_total"] += 1
            if status in ("READY_FOR_GENERATION", "READY_WITH_WARNINGS"):
                self._summary["ready_count"] += 1
            elif status == "CONTEXT_OVERFLOW":
                self._summary["overflow_count"] += 1
            elif status == "SECURITY_REJECTED":
                self._summary["security_rejected_count"] += 1
            self._summary["total_deduplicated"] += deduplicated
            self._summary["total_compressed"] += compressed

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._summary)

    @staticmethod
    def prometheus_payload() -> bytes:
        return generate_latest(_REGISTRY)


metrics_recorder = ContextMetricsRecorder()
