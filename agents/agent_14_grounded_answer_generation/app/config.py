"""Centralized Configuration, Provider Privacy/Residency Policies & Task Profiles for Agent 14."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

try:
    from dotenv import load_dotenv
    _ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"
    if _ROOT_ENV.exists():
        load_dotenv(dotenv_path=_ROOT_ENV, override=False)
except Exception:
    pass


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
class TaskProfile:
    name: str
    temperature: float
    top_p: float
    max_output_tokens: int


TASK_PROFILES: Dict[str, TaskProfile] = {
    "factual_qa": TaskProfile(name="factual_qa", temperature=0.1, top_p=0.95, max_output_tokens=1024),
    "policy_answer": TaskProfile(name="policy_answer", temperature=0.1, top_p=0.90, max_output_tokens=1200),
    "summarization": TaskProfile(name="summarization", temperature=0.2, top_p=0.95, max_output_tokens=1536),
    "comparison": TaskProfile(name="comparison", temperature=0.1, top_p=0.90, max_output_tokens=1536),
    "multi_document": TaskProfile(name="multi_document", temperature=0.1, top_p=0.92, max_output_tokens=1536),
    "decomposed": TaskProfile(name="decomposed", temperature=0.1, top_p=0.92, max_output_tokens=1600),
    "conflicted": TaskProfile(name="conflicted", temperature=0.05, top_p=0.90, max_output_tokens=1200),
}


@dataclass(frozen=True)
class Agent14Settings:
    AGENT_ID: str = "agent_14_grounded_answer_generation"
    SERVICE_NAME: str = "Agent 14: Grounded Answer Generation Agent"
    AGENT_VERSION: str = "1.0.0"
    SCHEMA_VERSION: str = "1.0.0"
    AGENT_14_ENABLED: bool = field(default_factory=lambda: _env_bool("AGENT_14_ENABLED", True))

    # Default Provider & Fallback Ordering (reads keys exclusively from env vars)
    DEFAULT_PROVIDER: str = field(default_factory=lambda: os.getenv("AGENT_14_DEFAULT_PROVIDER", "gemini"))
    DEFAULT_MODEL: str = field(
        default_factory=lambda: os.getenv(
            "AGENT_14_DEFAULT_MODEL",
            os.getenv("GEMINI_MODEL", os.getenv("DEFAULT_LLM_MODEL", "gemini-3.1-flash-lite-preview")),
        )
    )
    FALLBACK_PROVIDERS: List[str] = field(
        default_factory=lambda: [
            p.strip().lower()
            for p in os.getenv("AGENT_14_FALLBACK_PROVIDERS", "openai,groq,anthropic,ollama").split(",")
            if p.strip()
        ]
    )

    # Provider Endpoints & Keys (strictly env-driven; never hardcoded)
    OPENAI_API_KEY: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    OPENAI_BASE_URL: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    GEMINI_API_KEY: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "")))
    ANTHROPIC_API_KEY: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    GROQ_API_KEY: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY") or os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY") or ""
    )
    GROK_BASE_URL: str = field(default_factory=lambda: os.getenv("GROK_API_BASE_URL", "https://api.groq.com/openai/v1"))
    GROK_MODEL: str = field(default_factory=lambda: os.getenv("GROK_MODEL", os.getenv("FALLBACK_LLM_MODEL", "openai/gpt-oss-120b")))
    OLLAMA_BASE_URL: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))

    # Data Residency & Privacy Governance
    DEFAULT_ALLOWED_PROVIDERS: List[str] = field(
        default_factory=lambda: [
            p.strip().lower()
            for p in os.getenv("AGENT_14_ALLOWED_PROVIDERS", "gemini,openai,anthropic,groq,ollama").split(",")
            if p.strip()
        ]
    )
    LOCAL_ONLY_DATA_RESIDENCY: bool = field(default_factory=lambda: _env_bool("AGENT_14_LOCAL_ONLY", False))

    # Grounding & Repair Bounds
    MIN_ENTAILMENT_THRESHOLD: float = field(default_factory=lambda: _env_float("AGENT_14_MIN_ENTAILMENT", 0.32))
    TARGET_CITATION_COVERAGE: float = field(default_factory=lambda: _env_float("AGENT_14_CITATION_COVERAGE", 1.0))
    MAX_REGENERATION_ATTEMPTS: int = field(default_factory=lambda: _env_int("AGENT_14_MAX_REGENERATION", 1))

    # Reliability, Timeouts & Circuit Breaker
    CONNECT_TIMEOUT_SECONDS: float = field(default_factory=lambda: _env_float("AGENT_14_CONNECT_TIMEOUT", 5.0))
    GENERATION_TIMEOUT_SECONDS: float = field(default_factory=lambda: _env_float("AGENT_14_GENERATION_TIMEOUT", 25.0))
    STREAM_IDLE_TIMEOUT_SECONDS: float = field(default_factory=lambda: _env_float("AGENT_14_STREAM_IDLE_TIMEOUT", 10.0))
    STREAM_HEARTBEAT_SECONDS: float = field(default_factory=lambda: _env_float("AGENT_14_STREAM_HEARTBEAT", 2.0))
    MAX_RETRIES_PER_PROVIDER: int = field(default_factory=lambda: _env_int("AGENT_14_MAX_RETRIES", 2))
    RETRY_BASE_SECONDS: float = field(default_factory=lambda: _env_float("AGENT_14_RETRY_BASE", 0.1))
    CIRCUIT_BREAKER_THRESHOLD: int = field(default_factory=lambda: _env_int("AGENT_14_CB_THRESHOLD", 4))
    CIRCUIT_BREAKER_RESET_SECONDS: float = field(default_factory=lambda: _env_float("AGENT_14_CB_RESET", 30.0))

    # Streaming Security Default
    VALIDATED_STREAMING_DEFAULT: bool = field(default_factory=lambda: _env_bool("AGENT_14_VALIDATED_STREAM", True))
    FAIL_CLOSED_ON_AUTH: bool = field(default_factory=lambda: _env_bool("AGENT_14_FAIL_CLOSED_ON_AUTH", True))


settings = Agent14Settings()
