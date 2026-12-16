"""Environment-driven configuration for Agent 05: Query Intake and Validation Agent."""
from pathlib import Path
from typing import Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Agent05Settings(BaseSettings):
    """Validated settings for Agent 05 loaded from environment and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Service Identity & Runtime
    APP_ENV: str = "development"
    AGENT_05_HOST: str = "0.0.0.0"
    AGENT_05_PORT: int = 8005
    API_VERSION: str = "v1"
    AGENT_VERSION: str = "1.0.0"
    SERVICE_NAME: str = "agent_05_query_intake_validation"
    OTEL_SERVICE_NAME: str = "agent-05-query-intake"
    LOG_LEVEL: str = "INFO"

    # Security & Secrets (reuses central SECRET_KEY for HS256 JWT verification)
    SECRET_KEY: str = "secret-rag-key-change-in-production"
    ALLOW_COOKIE_AUTH: bool = True

    # Database & Redis
    DATABASE_URL: str = "sqlite:///./storage_data/ingestion.db"
    REDIS_URL: Optional[str] = None
    REDIS_SOCKET_TIMEOUT_SECONDS: float = 1.5
    REDIS_SSL_CA_CERTS: Optional[str] = None

    # Payload & Query Length Validation
    MAX_PAYLOAD_BYTES: int = Field(default=65536, ge=256)
    MIN_QUERY_CHARS: int = Field(default=1, ge=1)
    MAX_QUERY_CHARS: int = Field(default=10000, ge=10)
    MAX_QUERY_TOKENS: Optional[int] = Field(default=512, ge=1)
    EMBEDDING_TOKENIZER_MODEL: str = "BAAI/bge-small-en-v1.5"

    # Query Normalization Policy
    PRESERVE_LINE_BREAKS: bool = True
    COLLAPSE_WHITESPACE: bool = True

    # Language Detection Policy
    SUPPORTED_LANGUAGES: str = "en,hi"
    MIN_LANG_DETECT_CHARS: int = Field(default=8, ge=1)
    MIN_LANG_CONFIDENCE: float = Field(default=0.55, ge=0.0, le=1.0)
    ALLOW_SHORT_QUERY_UNKNOWN: bool = True
    ALLOW_MIXED_LANGUAGE: bool = True
    REJECT_UNSUPPORTED_LANGUAGE: bool = True

    # Rate Limiting (Sliding Window)
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_PER_USER: int = Field(default=20, ge=1)
    RATE_LIMIT_PER_TENANT: int = Field(default=200, ge=1)
    RATE_LIMIT_PER_IP: int = Field(default=40, ge=1)
    RATE_LIMIT_WINDOW_SECONDS: int = Field(default=60, ge=1)
    RATE_LIMIT_BURST_MULTIPLIER: float = Field(default=1.5, ge=1.0)
    RATE_LIMIT_FAIL_OPEN: bool = True
    TRUST_PROXY_HEADERS: bool = False
    TRUSTED_PROXY_IPS: str = "127.0.0.1,::1"

    # Privacy, Retention & Audit Logging
    STORE_RAW_QUERY: bool = True
    REDACT_LOGS: bool = True
    DATA_RETENTION_DAYS: int = Field(default=90, ge=1)

    # Downstream Agent 06 Dispatch
    AGENT_06_DISPATCH_MODE: str = "internal"  # internal | rest | queue
    AGENT_06_URL: Optional[str] = None
    AGENT_06_TIMEOUT_SECONDS: float = Field(default=5.0, ge=0.1)
    AGENT_06_MAX_RETRIES: int = Field(default=2, ge=0, le=5)

    @field_validator("APP_ENV")
    @classmethod
    def validate_app_env(cls, v: str) -> str:
        allowed = {"development", "staging", "production", "test"}
        val = v.strip().lower()
        if val not in allowed:
            raise ValueError(f"APP_ENV must be one of {sorted(allowed)}")
        return val

    @field_validator("AGENT_06_DISPATCH_MODE")
    @classmethod
    def validate_dispatch_mode(cls, v: str) -> str:
        allowed = {"internal", "rest", "queue"}
        val = v.strip().lower()
        if val not in allowed:
            raise ValueError(f"AGENT_06_DISPATCH_MODE must be one of {sorted(allowed)}")
        return val

    @property
    def supported_languages_set(self) -> set[str]:
        return {lang.strip().lower() for lang in self.SUPPORTED_LANGUAGES.split(",") if lang.strip()}

    @property
    def trusted_proxy_ips_set(self) -> set[str]:
        return {ip.strip() for ip in self.TRUSTED_PROXY_IPS.split(",") if ip.strip()}


settings = Agent05Settings()
