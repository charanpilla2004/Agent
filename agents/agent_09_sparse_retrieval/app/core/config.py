"""Environment-driven configuration for Agent 9: Sparse Retrieval Agent."""
from typing import Dict, List, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Agent9Settings(BaseSettings):
    """Settings loaded from environment and .env for lexical/BM25 retrieval."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    AGENT_9_ENABLED: bool = True
    AGENT_NAME: str = "Agent 9"
    SERVICE_NAME: str = "agent_09_sparse_retrieval"
    AGENT_VERSION: str = "1.0.0"
    AGENT_9_HOST: str = "0.0.0.0"
    AGENT_9_PORT: int = 8009
    LOG_LEVEL: str = "INFO"

    # Search Backend Configuration: local_bm25 | elasticsearch | opensearch
    SPARSE_BACKEND: str = "local_bm25"
    SEARCH_ENGINE_URL: Optional[str] = None
    SEARCH_ENGINE_USERNAME: Optional[str] = None
    SEARCH_ENGINE_PASSWORD: Optional[str] = None
    SEARCH_ENGINE_API_KEY: Optional[str] = None
    SEARCH_ENGINE_TLS_ENABLED: bool = False
    SEARCH_ENGINE_TLS_VERIFY: bool = True
    SEARCH_ENGINE_CA_CERT: Optional[str] = None

    # Index & Mapping Settings
    SPARSE_INDEX_NAME: str = "rag_sparse_chunks_v1"
    SPARSE_INDEX_ALIAS: str = "rag_sparse_chunks_active"
    SPARSE_INDEX_VERSION: str = "v1"
    SPARSE_ANALYZER_VERSION: str = "v1"
    AUTO_SYNC_FROM_CHUNKS_DB: bool = True

    # BM25 Scoring & Field Boosts
    BM25_K1: float = Field(default=1.5, ge=0.1, le=5.0)
    BM25_B: float = Field(default=0.75, ge=0.0, le=1.0)
    FIELD_BOOST_TITLE: float = Field(default=3.0, ge=0.1, le=20.0)
    FIELD_BOOST_HEADING: float = Field(default=3.0, ge=0.1, le=20.0)
    FIELD_BOOST_KEYWORDS: float = Field(default=2.0, ge=0.1, le=20.0)
    FIELD_BOOST_BODY: float = Field(default=1.0, ge=0.1, le=20.0)
    EXACT_KEYWORD_BOOST: float = Field(default=2.0, ge=0.0, le=50.0)
    EXACT_IDENTIFIER_BOOST: float = Field(default=6.0, ge=0.0, le=50.0)
    PHRASE_MATCH_BOOST: float = Field(default=3.5, ge=0.0, le=50.0)
    PROXIMITY_MATCH_BOOST: float = Field(default=2.5, ge=0.0, le=50.0)

    # Top-K, Phrase & Fuzzy Matching Controls
    DEFAULT_TOP_K: int = Field(default=10, ge=1, le=100)
    MAX_TOP_K: int = Field(default=50, ge=1, le=200)
    CANDIDATE_OVERFETCH_MULTIPLIER: float = Field(default=2.0, ge=1.0, le=5.0)
    PHRASE_SLOP: int = Field(default=1, ge=0, le=10)
    PROXIMITY_MAX_SPAN: int = Field(default=5, ge=1, le=30)
    FUZZY_ENABLED: bool = True
    FUZZY_MAX_EDIT_DISTANCE: int = Field(default=1, ge=0, le=2)
    FUZZY_MIN_TERM_LENGTH: int = Field(default=5, ge=3, le=12)

    # Execution, Caching & Lifecycle
    SEARCH_TIMEOUT_SECONDS: float = Field(default=5.0, ge=0.2, le=60.0)
    BULK_INDEX_BATCH_SIZE: int = Field(default=100, ge=1, le=2000)
    MAX_RETRIES: int = Field(default=2, ge=0, le=5)
    RETRY_BACKOFF_BASE: float = Field(default=0.05, ge=0.005, le=5.0)
    CACHE_TTL_SECONDS: int = Field(default=300, ge=0, le=86400)
    MAX_QUERY_CHARS: int = Field(default=8000, ge=20)
    MAX_QUERIES_PER_REQUEST: int = Field(default=12, ge=1, le=50)

    ALLOWLISTED_FILTER_FIELDS: List[str] = [
        "document_id",
        "knowledge_base_id",
        "domain",
        "subdomain",
        "document_type",
        "department",
        "language",
        "document_status",
        "document_version",
        "effective_date",
        "classification",
        "sensitivity_level",
        "page_number",
        "chunk_type",
    ]

    # Configurable Custom Identifier Patterns {type_name: regex}
    CUSTOM_IDENTIFIER_PATTERNS: Dict[str, str] = {}


settings = Agent9Settings()
