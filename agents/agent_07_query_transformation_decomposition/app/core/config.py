"""Environment-driven settings for Agent 7: Query Transformation and Decomposition Agent."""
import os
from typing import Dict, List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_TERMINOLOGY_MAP: Dict[str, List[str]] = {
    "leave": ["paid time off", "annual leave entitlement", "leave eligibility", "leave accrual"],
    "leaves": ["leave entitlement", "paid time off", "annual leave allowance"],
    "pto": ["paid time off", "annual leave", "vacation allowance"],
    "sick leave": ["medical leave", "illness time off", "sick time accrual"],
    "permanent": ["full-time regular", "permanent employee", "FTE"],
    "contract": ["contractor", "fixed-term contingent worker", "contractual staff"],
    "contractors": ["contract employees", "contingent workers", "fixed-term contractors"],
    "remote": ["work from home", "telecommute", "offsite work"],
    "wfh": ["work from home", "remote work policy", "telework guidelines"],
    "security": ["information security", "cybersecurity controls", "data protection"],
    "sla": ["service level agreement", "response time commitment"],
    "nda": ["non-disclosure agreement", "confidentiality agreement"],
    "mfa": ["multi-factor authentication", "two-factor authentication"],
    "carry-forward": ["leave rollover", "unused leave carry over", "accrual carryover"],
    "carry forward": ["leave rollover", "unused leave carry over"],
    "reimbursement": ["expense claim", "travel reimbursement", "expense repayment"],
    "onboarding": ["new hire orientation", "employee induction"],
    "retention": ["employee retention", "attrition mitigation"],
}


class Agent7Settings(BaseSettings):
    """Configuration for Agent 7 reusing existing LLM, embedding, and DB settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Agent Identity
    AGENT_7_ENABLED: bool = True
    AGENT_NAME: str = "Agent 7"
    SERVICE_NAME: str = "agent_07_query_transformation_decomposition"
    AGENT_VERSION: str = "1.0.0"
    PROMPT_VERSION: str = "v1.0.0"
    AGENT_7_HOST: str = "0.0.0.0"
    AGENT_7_PORT: int = 8007
    LOG_LEVEL: str = "INFO"

    # Reused LLM & Embedding settings
    LLM_PROVIDER: str = "gemini"
    LLM_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
    LLM_TIMEOUT_SECONDS: float = Field(default=25.0, ge=0.5, le=60.0)
    USE_LLM: bool = True
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIMENSION: int = 384

    # Budget & Limits
    AGENT_7_MAX_QUERIES: int = Field(default=6, ge=1, le=20)
    AGENT_7_MAX_SUBQUESTIONS: int = Field(default=8, ge=1, le=20)
    AGENT_7_MAX_HYDE_PASSAGES: int = Field(default=1, ge=0, le=5)
    AGENT_7_MAX_RETRIES: int = Field(default=1, ge=0, le=3)
    AGENT_7_MAX_ROUNDS: int = Field(default=2, ge=1, le=4)
    AGENT_7_MAX_HOPS: int = Field(default=6, ge=1, le=10)
    MAX_QUERY_CHARS: int = Field(default=8000, ge=20, le=32000)
    MAX_PAYLOAD_BYTES: int = Field(default=131072, ge=1024)

    # Budget tiers by complexity
    SIMPLE_MAX_VARIANTS: int = 2
    COMPOUND_MAX_VARIANTS: int = 4
    COMPLEX_MAX_VARIANTS: int = 6

    # Feature Enablement Switches
    AGENT_7_ENABLE_QUERY_REWRITING: bool = True
    AGENT_7_ENABLE_QUERY_EXPANSION: bool = True
    AGENT_7_ENABLE_MULTI_QUERY: bool = True
    AGENT_7_ENABLE_HYDE: bool = True
    AGENT_7_ENABLE_DECOMPOSITION: bool = True
    AGENT_7_ENABLE_MULTI_HOP: bool = True
    USE_HYDE_EMBEDDING_IN_PLAN: bool = True

    # Validation thresholds
    MIN_SEMANTIC_SIMILARITY: float = Field(default=0.25, ge=0.0, le=1.0)
    DEDUP_SEMANTIC_THRESHOLD: float = Field(default=0.96, ge=0.5, le=1.0)

    # Database (reuses ingestion.db unless overridden)
    DATABASE_URL: str = "sqlite:///./storage_data/ingestion.db"


settings = Agent7Settings()
