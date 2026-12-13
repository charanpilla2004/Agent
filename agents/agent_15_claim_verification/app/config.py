"""Centralized Environment-Driven Configuration for Agent 15 Claim & Citation Verification."""
import os
from dataclasses import dataclass, field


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
class Agent15Settings:
    AGENT_ID: str = "agent_15_claim_verification"
    SERVICE_NAME: str = "Agent 15: Claim and Citation Verification Agent"
    VERIFICATION_VERSION: str = "1.0.0"
    APP_ENV: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    APP_PORT: int = field(default_factory=lambda: _env_int("APP_PORT", 8015))
    AGENT_15_ENABLED: bool = field(default_factory=lambda: _env_bool("AGENT_15_ENABLED", True))

    # Optional External Infrastructure (no automatic startup downloads!)
    REDIS_URL: str = field(default_factory=lambda: os.getenv("REDIS_URL", ""))
    LLM_PROVIDER: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini"))
    LLM_MODEL: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gemini-1.5-flash"))
    LLM_API_KEY: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", os.getenv("GEMINI_API_KEY", "")))
    NLI_MODEL_NAME: str = field(default_factory=lambda: os.getenv("NLI_MODEL_NAME", "cross-encoder/nli-deberta-v3-small"))
    EMBEDDING_MODEL_NAME: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5"))
    AUTO_DOWNLOAD_MODELS: bool = field(default_factory=lambda: _env_bool("AUTO_DOWNLOAD_MODELS", False))

    # Verification Feature Switches
    ENABLE_LLM_JUDGE: bool = field(default_factory=lambda: _env_bool("ENABLE_LLM_JUDGE", False))
    ENABLE_NLI_VERIFICATION: bool = field(default_factory=lambda: _env_bool("ENABLE_NLI_VERIFICATION", True))
    ENABLE_NUMERICAL_VERIFICATION: bool = field(default_factory=lambda: _env_bool("ENABLE_NUMERICAL_VERIFICATION", True))
    ENABLE_EXCEPTION_DETECTION: bool = field(default_factory=lambda: _env_bool("ENABLE_EXCEPTION_DETECTION", True))

    # Calibrated Thresholds & Bounds
    MAX_REGENERATION_ATTEMPTS: int = field(default_factory=lambda: _env_int("MAX_REGENERATION_ATTEMPTS", 2))
    VERIFICATION_TIMEOUT_SECONDS: float = field(default_factory=lambda: _env_float("VERIFICATION_TIMEOUT", 15.0))
    ENTAILMENT_SUPPORT_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_15_ENTAILMENT_THRESHOLD", 0.34))
    PARTIAL_SUPPORT_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_15_PARTIAL_THRESHOLD", 0.18))
    ENTITY_FUZZY_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_15_ENTITY_FUZZY", 0.85))
    MAX_ANSWER_CHARS: int = field(default_factory=lambda: _env_int("AGENT_15_MAX_ANSWER_CHARS", 32000))
    MAX_EVIDENCE_ITEMS: int = field(default_factory=lambda: _env_int("AGENT_15_MAX_EVIDENCE", 120))

    # Reliability & Security
    FAIL_CLOSED_ON_AUTH: bool = field(default_factory=lambda: _env_bool("AGENT_15_FAIL_CLOSED_ON_AUTH", True))
    CACHE_TTL_SECONDS: int = field(default_factory=lambda: _env_int("AGENT_15_CACHE_TTL", 300))
    CIRCUIT_BREAKER_THRESHOLD: int = field(default_factory=lambda: _env_int("AGENT_15_CB_THRESHOLD", 4))
    CIRCUIT_BREAKER_RESET_SECONDS: float = field(default_factory=lambda: _env_float("AGENT_15_CB_RESET", 30.0))
    LOG_LEVEL: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))


settings = Agent15Settings()
