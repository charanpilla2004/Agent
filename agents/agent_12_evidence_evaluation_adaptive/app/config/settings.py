"""Configuration Management for Agent 12 — Evidence Evaluation & Adaptive Retrieval."""
import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Agent12Settings:
    """Environment-driven settings with deterministic production defaults."""

    AGENT_ID: str = "agent_12_evidence_evaluation_adaptive"
    SERVICE_NAME: str = "Agent 12: Evidence Evaluation and Adaptive Retrieval Agent"
    SCHEMA_VERSION: str = "1.0.0"
    POLICY_VERSION: str = "v1.0.0"
    AGENT_12_ENABLED: bool = field(default_factory=lambda: _env_bool("AGENT_12_ENABLED", True))

    # LLM & Cross-Encoder Integration
    USE_LLM_JUDGE: bool = field(default_factory=lambda: _env_bool("AGENT_12_USE_LLM_JUDGE", False))
    USE_LLM_CONTRADICTION: bool = field(default_factory=lambda: _env_bool("AGENT_12_USE_LLM_CONTRADICTION", False))
    LLM_TIMEOUT_SECONDS: float = field(default_factory=lambda: _env_float("AGENT_12_LLM_TIMEOUT_SECONDS", 25.0))
    REUSE_AGENT_11_SCORES: bool = field(default_factory=lambda: _env_bool("AGENT_12_REUSE_AGENT_11_SCORES", True))
    ENABLE_EMBEDDING_REDUNDANCY: bool = field(default_factory=lambda: _env_bool("AGENT_12_ENABLE_EMBEDDING_REDUNDANCY", True))

    # Thresholds & Gates
    HIGH_RELEVANCE_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_12_HIGH_RELEVANCE_THRESHOLD", 0.68))
    MEDIUM_RELEVANCE_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_12_MEDIUM_RELEVANCE_THRESHOLD", 0.42))
    LOW_RELEVANCE_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_12_LOW_RELEVANCE_THRESHOLD", 0.22))
    SUFFICIENCY_PASS_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_12_SUFFICIENCY_PASS_THRESHOLD", 0.72))
    SUFFICIENCY_PARTIAL_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_12_SUFFICIENCY_PARTIAL_THRESHOLD", 0.48))
    SEMANTIC_DUPLICATE_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_12_SEMANTIC_DUPLICATE_THRESHOLD", 0.92))
    MMR_LAMBDA: float = field(default_factory=lambda: _env_float("AGENT_12_MMR_LAMBDA", 0.72))
    MAX_EVIDENCE_FOR_GENERATION: int = field(default_factory=lambda: _env_int("AGENT_12_MAX_EVIDENCE_FOR_GENERATION", 12))
    MAX_CHUNKS_PER_DOCUMENT: int = field(default_factory=lambda: _env_int("AGENT_12_MAX_CHUNKS_PER_DOCUMENT", 5))
    MAX_EVIDENCE_INPUT_COUNT: int = field(default_factory=lambda: _env_int("AGENT_12_MAX_EVIDENCE_INPUT_COUNT", 100))

    # Retry & Infinite-Loop Protection Defaults
    MAX_RETRIEVAL_ROUNDS: int = field(default_factory=lambda: _env_int("AGENT_12_MAX_RETRIEVAL_ROUNDS", 3))
    MAX_QUERIES_PER_ROUND: int = field(default_factory=lambda: _env_int("AGENT_12_MAX_QUERIES_PER_ROUND", 4))
    MAX_TOTAL_CANDIDATES: int = field(default_factory=lambda: _env_int("AGENT_12_MAX_TOTAL_CANDIDATES", 60))
    MAX_REFORMULATIONS: int = field(default_factory=lambda: _env_int("AGENT_12_MAX_REFORMULATIONS", 2))
    MAX_LATENCY_SECONDS: float = field(default_factory=lambda: _env_float("AGENT_12_MAX_LATENCY_SECONDS", 15.0))
    MAX_REPEATED_CHUNK_RATIO: float = field(default_factory=lambda: _env_float("AGENT_12_MAX_REPEATED_CHUNK_RATIO", 0.80))
    MIN_COVERAGE_GAIN_DELTA: float = field(default_factory=lambda: _env_float("AGENT_12_MIN_COVERAGE_GAIN_DELTA", 0.05))
    MIN_RELEVANCE_GAIN_DELTA: float = field(default_factory=lambda: _env_float("AGENT_12_MIN_RELEVANCE_GAIN_DELTA", 0.03))
    RETRY_BASE_BACKOFF_SECONDS: float = field(default_factory=lambda: _env_float("AGENT_12_RETRY_BASE_BACKOFF_SECONDS", 0.05))

    # Persistence & Security
    FAIL_CLOSED_ON_AUTH_MISSING: bool = field(default_factory=lambda: _env_bool("AGENT_12_FAIL_CLOSED_ON_AUTH_MISSING", True))
    EXTERNAL_SEARCH_ENABLED: bool = field(default_factory=lambda: _env_bool("AGENT_12_EXTERNAL_SEARCH_ENABLED", False))
    MAX_EVALUATION_TEXT_CHARS: int = field(default_factory=lambda: _env_int("AGENT_12_MAX_EVALUATION_TEXT_CHARS", 12000))


settings = Agent12Settings()
