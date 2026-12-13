"""Prometheus-compatible observability metrics for Agent 05.
Never records raw user queries, tokens, passwords, or confidential text as metric labels.
"""
try:
    from prometheus_client import Counter, Histogram
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

    class _DummyMetric:
        def __init__(self, *args, **kwargs):
            pass

        def labels(self, *args, **kwargs):
            return self

        def inc(self, amount: float = 1.0):
            pass

        def observe(self, value: float):
            pass

    Counter = Histogram = _DummyMetric


CHAT_REQUESTS_TOTAL = Counter(
    "agent05_chat_requests_total",
    "Total incoming chat intake requests",
    ["status", "error_code"],
)

AUTH_FAILURES_TOTAL = Counter(
    "agent05_auth_failures_total",
    "Authentication failures at Agent 05 boundary",
    ["reason"],
)

AUTHZ_FAILURES_TOTAL = Counter(
    "agent05_authz_failures_total",
    "Authorization / conversation ownership failures",
    ["reason"],
)

RATE_LIMITED_TOTAL = Counter(
    "agent05_rate_limited_total",
    "Total requests rejected due to rate limiting",
    ["scope"],
)

UNSUPPORTED_LANGUAGE_TOTAL = Counter(
    "agent05_unsupported_language_total",
    "Total queries rejected or flagged for unsupported language",
    ["language_status"],
)

DEPENDENCY_FAILURES_TOTAL = Counter(
    "agent05_dependency_failures_total",
    "Dependency failure occurrences",
    ["dependency"],  # database, redis, language_detector, dispatcher
)

VALIDATION_LATENCY_SECONDS = Histogram(
    "agent05_validation_latency_seconds",
    "Latency of Agent 05 deterministic intake and validation pipeline",
    ["status"],
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
