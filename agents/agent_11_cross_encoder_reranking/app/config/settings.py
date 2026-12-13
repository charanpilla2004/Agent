"""Environment-Driven Settings for Agent 11 Cross-Encoder Reranking."""
from typing import Dict, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from agents.agent_11_cross_encoder_reranking.app.config.reranker_config import ThresholdPolicy


class Agent11Settings(BaseSettings):
    """Centralized validated configuration for Agent 11."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    AGENT_11_ENABLED: bool = True
    AGENT_NAME: str = "Agent 11"
    SERVICE_NAME: str = "agent_11_cross_encoder_reranking"
    AGENT_VERSION: str = "1.0.0"
    CONFIG_VERSION: str = "v1.0.0"
    AGENT_11_HOST: str = "0.0.0.0"
    AGENT_11_PORT: int = 8011
    LOG_LEVEL: str = "INFO"

    # Model & Inference Defaults
    DEFAULT_MODEL_ID: str = "reranker-bge-v2-m3"
    SECONDARY_MODEL_ID: Optional[str] = "reranker-ms-marco-minilm-l6"
    MODEL_DEVICE: str = "auto"  # auto | cpu | cuda | mps
    LOCAL_FILES_ONLY: bool = True
    FALLBACK_TOKENIZER_NAME: str = "BAAI/bge-small-en-v1.5"
    BATCH_SIZE: int = Field(default=16, ge=1, le=256)
    MAX_CANDIDATES: int = Field(default=100, ge=1, le=1000)
    MAX_TEXT_CHARS: int = Field(default=16000, ge=100, le=100000)
    MAX_QUERY_CHARS: int = Field(default=4000, ge=10, le=32000)
    DEFAULT_TOP_N: int = Field(default=5, ge=1, le=100)
    INFERENCE_TIMEOUT_SECONDS: float = Field(default=5.0, ge=0.1, le=120.0)
    CONCURRENCY_LIMIT: int = Field(default=2, ge=1, le=16)

    # Context Enrichment & Diversity
    CONTEXT_ENRICHMENT_ENABLED: bool = True
    CONTEXT_MAX_PARENT_CHARS: int = Field(default=800, ge=100, le=4000)
    DIVERSITY_ENABLED: bool = False
    DIVERSITY_MAX_PER_DOC: int = Field(default=3, ge=1, le=50)
    DIVERSITY_MMR_LAMBDA: float = Field(default=0.7, ge=0.0, le=1.0)

    # Thresholds & Fallback
    THRESHOLD_POLICY: ThresholdPolicy = ThresholdPolicy.FALLBACK_TO_FUSION
    QUERY_TYPE_THRESHOLD_OFFSETS: Dict[str, float] = Field(
        default_factory=lambda: {"factual": 0.05, "comparison": -0.05, "summarization": -0.1}
    )

    # Reliability & Caching
    MAX_RETRIES: int = Field(default=2, ge=0, le=5)
    RETRY_BACKOFF_BASE: float = Field(default=0.05, ge=0.005, le=5.0)
    CIRCUIT_BREAKER_THRESHOLD: int = Field(default=3, ge=1, le=50)
    CIRCUIT_BREAKER_RESET_SECONDS: float = Field(default=30.0, ge=1.0, le=600.0)
    CACHE_ENABLED: bool = True
    CACHE_TTL_SECONDS: int = Field(default=300, ge=0, le=86400)


settings = Agent11Settings()
