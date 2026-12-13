"""Centralized Environment-Driven Settings & Prioritization Weights for Agent 13."""
import os
from dataclasses import dataclass, field
from typing import Dict


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    return default if raw is None else raw.strip().lower() in {"1", "true", "yes", "on"}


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
class Agent13Settings:
    AGENT_ID: str = "agent_13_context_engineering_assembly"
    SERVICE_NAME: str = "Agent 13: Context Engineering and Assembly Agent"
    SCHEMA_VERSION: str = "1.0"
    AGENT_13_ENABLED: bool = field(default_factory=lambda: _env_bool("AGENT_13_ENABLED", True))

    # Security & Verification
    FAIL_CLOSED_ON_AUTH_UNVERIFIED: bool = field(default_factory=lambda: _env_bool("AGENT_13_FAIL_CLOSED_ON_AUTH", True))
    MAX_REQUEST_EVIDENCE_ITEMS: int = field(default_factory=lambda: _env_int("AGENT_13_MAX_REQUEST_EVIDENCE", 120))

    # Parent & Neighbor Expansion Limits
    MAX_PARENT_EXPANSION_DEPTH: int = field(default_factory=lambda: _env_int("AGENT_13_MAX_PARENT_DEPTH", 2))
    MAX_PARENT_EXPANSION_TOKENS: int = field(default_factory=lambda: _env_int("AGENT_13_MAX_PARENT_TOKENS", 900))
    MAX_NEIGHBORS_PER_EVIDENCE: int = field(default_factory=lambda: _env_int("AGENT_13_MAX_NEIGHBORS", 2))
    MAX_NEIGHBOR_EXPANSION_TOKENS: int = field(default_factory=lambda: _env_int("AGENT_13_MAX_NEIGHBOR_TOKENS", 600))
    NEIGHBOR_RELEVANCE_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_13_NEIGHBOR_THRESHOLD", 0.12))

    # Deduplication & Near-Duplicate LSH
    MINHASH_NUM_PERMS: int = field(default_factory=lambda: _env_int("AGENT_13_MINHASH_PERMS", 64))
    SHINGLE_SIZE: int = field(default_factory=lambda: _env_int("AGENT_13_SHINGLE_SIZE", 3))
    NEAR_DUPLICATE_JACCARD_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_13_NEAR_DUP_JACCARD", 0.82))
    NEAR_DUPLICATE_COSINE_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_13_NEAR_DUP_COSINE", 0.91))

    # Prioritization Weights (normalized automatically)
    WEIGHT_RELEVANCE: float = field(default_factory=lambda: _env_float("AGENT_13_W_RELEVANCE", 0.25))
    WEIGHT_COVERAGE: float = field(default_factory=lambda: _env_float("AGENT_13_W_COVERAGE", 0.20))
    WEIGHT_AUTHORITY: float = field(default_factory=lambda: _env_float("AGENT_13_W_AUTHORITY", 0.15))
    WEIGHT_FRESHNESS: float = field(default_factory=lambda: _env_float("AGENT_13_W_FRESHNESS", 0.10))
    WEIGHT_SPECIFICITY: float = field(default_factory=lambda: _env_float("AGENT_13_W_SPECIFICITY", 0.08))
    WEIGHT_COMPLETENESS: float = field(default_factory=lambda: _env_float("AGENT_13_W_COMPLETENESS", 0.07))
    WEIGHT_PROVENANCE: float = field(default_factory=lambda: _env_float("AGENT_13_W_PROVENANCE", 0.05))
    WEIGHT_EXCEPTION_BOOST: float = field(default_factory=lambda: _env_float("AGENT_13_W_EXCEPTION", 0.05))
    WEIGHT_CONFLICT_BOOST: float = field(default_factory=lambda: _env_float("AGENT_13_W_CONFLICT", 0.05))

    # MMR Diversity & Selection
    MMR_LAMBDA: float = field(default_factory=lambda: _env_float("AGENT_13_MMR_LAMBDA", 0.72))
    MMR_MAX_EVIDENCE: int = field(default_factory=lambda: _env_int("AGENT_13_MMR_MAX_EVIDENCE", 20))

    # Token Budgeting & Compression
    DEFAULT_MODEL_NAME: str = field(default_factory=lambda: os.getenv("AGENT_13_DEFAULT_MODEL", "gemini-1.5-flash"))
    COMPRESSION_MIN_SENTENCE_RETENTION: int = field(default_factory=lambda: _env_int("AGENT_13_MIN_SENTENCES", 2))
    ALLOW_ABSTRACTIVE_COMPRESSION: bool = field(default_factory=lambda: _env_bool("AGENT_13_ALLOW_ABSTRACTIVE", False))

    # Optional Features
    ENABLE_RAPTOR_INTEGRATION: bool = field(default_factory=lambda: _env_bool("AGENT_13_ENABLE_RAPTOR", True))
    ENABLE_PROPOSITION_EXTRACTION: bool = field(default_factory=lambda: _env_bool("AGENT_13_ENABLE_PROPOSITIONS", True))
    DEFAULT_ORDERING_STRATEGY: str = field(default_factory=lambda: os.getenv("AGENT_13_ORDERING_STRATEGY", "lost_in_the_middle"))

    # Resilience & Limits
    PROCESSING_TIMEOUT_SECONDS: float = field(default_factory=lambda: _env_float("AGENT_13_TIMEOUT_SECONDS", 15.0))
    MAX_DB_RETRIES: int = field(default_factory=lambda: _env_int("AGENT_13_MAX_DB_RETRIES", 2))

    def priority_weights(self) -> Dict[str, float]:
        raw = {
            "relevance": self.WEIGHT_RELEVANCE,
            "coverage": self.WEIGHT_COVERAGE,
            "authority": self.WEIGHT_AUTHORITY,
            "freshness": self.WEIGHT_FRESHNESS,
            "specificity": self.WEIGHT_SPECIFICITY,
            "completeness": self.WEIGHT_COMPLETENESS,
            "provenance": self.WEIGHT_PROVENANCE,
            "exception": self.WEIGHT_EXCEPTION_BOOST,
            "conflict": self.WEIGHT_CONFLICT_BOOST,
        }
        tot = sum(raw.values()) or 1.0
        return {k: v / tot for k, v in raw.items()}


settings = Agent13Settings()
