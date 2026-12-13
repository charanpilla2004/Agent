"""Prometheus instrumentation for Agent 7 monitoring and quality observability."""
from prometheus_client import Counter, Histogram

AGENT7_REQUESTS_TOTAL = Counter(
    "agent07_transformation_requests_total",
    "Total transformation requests processed by Agent 7",
    ["status", "complexity"],
)
AGENT7_TRANSFORMATION_LATENCY_SECONDS = Histogram(
    "agent07_transformation_latency_seconds",
    "Total processing latency of Agent 7",
    ["stage"],
)
AGENT7_LLM_LATENCY_SECONDS = Histogram(
    "agent07_llm_call_latency_seconds",
    "LLM inference latency inside Agent 7",
)
AGENT7_QUERIES_GENERATED_TOTAL = Counter(
    "agent07_queries_generated_total",
    "Generated queries by transformation method",
    ["method"],
)
AGENT7_VALIDATION_FAILURES_TOTAL = Counter(
    "agent07_validation_failures_total",
    "Total query transformation validation failures",
    ["reason"],
)
AGENT7_DUPLICATES_REMOVED_TOTAL = Counter(
    "agent07_duplicates_removed_total",
    "Total duplicate transformed queries removed",
)
AGENT7_HYDE_USAGE_TOTAL = Counter(
    "agent07_hyde_usage_total",
    "HyDE passage executions",
    ["outcome"],
)
AGENT7_DECOMPOSITION_TOTAL = Counter(
    "agent07_decomposition_total",
    "Question decomposition executions",
)
AGENT7_MULTI_HOP_TOTAL = Counter(
    "agent07_multi_hop_total",
    "Multi-hop plan executions",
)
AGENT7_FALLBACK_TOTAL = Counter(
    "agent07_fallback_total",
    "Fallback activations in Agent 7",
    ["reason"],
)
AGENT7_TOKENS_TOTAL = Counter(
    "agent07_llm_tokens_total",
    "Approximate LLM tokens consumed by Agent 7",
    ["direction"],
)
