"""Environment-driven configuration for Agent 8: Dense Retrieval Agent.

Reuses the existing ChromaDB & Embedding configuration from Agent 4 by default,
while supporting optional Qdrant URL/API settings when explicitly enabled.
"""
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_EMBEDDING_MODELS: Dict[str, dict] = {
    "bge-small": {
        "model_id": "bge-small",
        "model_name": "BAAI/bge-small-en-v1.5",
        "model_version": "5c38ec7c405ec47f44e8f80e69395292f8e1215b",
        "dimensions": 384,
        "distance_metric": "Cosine",
        "provider": "huggingface_local",
        "query_instruction": "Represent this sentence for searching relevant passages: ",
        "collection_name": "rag_chunks_bge_small_v1",
        "vector_name": None,
        "status": "ACTIVE",
    },
    "minilm-l6": {
        "model_id": "minilm-l6",
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "model_version": "7dbbc90392e29472293ae96364a37238489768f6",
        "dimensions": 384,
        "distance_metric": "Cosine",
        "provider": "huggingface_local",
        "query_instruction": "",
        "collection_name": "rag_chunks_minilm_l6_v1",
        "vector_name": None,
        "status": "ACTIVE",
    },
}


class Agent8Settings(BaseSettings):
    """Settings loaded from environment and .env matching existing RAG conventions."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    AGENT_8_ENABLED: bool = True
    AGENT_NAME: str = "Agent 8"
    SERVICE_NAME: str = "agent_08_dense_retrieval"
    AGENT_VERSION: str = "1.0.0"
    AGENT_8_HOST: str = "0.0.0.0"
    AGENT_8_PORT: int = 8008
    LOG_LEVEL: str = "INFO"

    # Active Vector Store Backend: chromadb (project default) | qdrant (optional remote)
    VECTOR_DB_PROVIDER: str = "chromadb"
    CHROMA_STORAGE_PATH: Path = Path("storage_data/chroma")
    CHROMA_HOST: Optional[str] = None
    CHROMA_PORT: Optional[int] = None
    COLLECTION_NAME: str = "rag_chunks_bge_small_v1"

    # Optional Qdrant Config (used only when VECTOR_DB_PROVIDER == 'qdrant')
    QDRANT_URL: Optional[str] = None
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_TIMEOUT: float = Field(default=5.0, ge=0.2, le=60.0)

    # Embedding Model Reuse (from Agent 4)
    EMBEDDING_PROVIDER: str = "huggingface_local"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_MODEL_VERSION: str = "5c38ec7c405ec47f44e8f80e69395292f8e1215b"
    EMBEDDING_DIMENSIONS: int = Field(default=384, ge=8)
    EMBEDDING_MAX_TOKENS: int = Field(default=512, ge=16)
    EMBEDDING_BATCH_SIZE: int = Field(default=32, ge=1, le=256)
    EMBEDDING_TIMEOUT: float = Field(default=10.0, ge=0.2, le=60.0)
    EMBEDDING_CACHE_TTL: int = Field(default=300, ge=0, le=86400)

    # Top-K & Search Execution
    DEFAULT_TOP_K: int = Field(default=10, ge=1, le=100)
    MAX_TOP_K: int = Field(default=50, ge=1, le=200)
    CANDIDATE_OVERFETCH_MULTIPLIER: float = Field(default=1.5, ge=1.0, le=5.0)
    DEFAULT_SEARCH_MODE: str = "approximate"  # approximate | exact
    DEFAULT_HNSW_EF: int = Field(default=100, ge=10, le=1000)
    SEARCH_TIMEOUT_SECONDS: float = Field(default=5.0, ge=0.2, le=60.0)
    MAX_CONCURRENT_SEARCHES: int = Field(default=6, ge=1, le=32)

    # Parent-Child Retrieval
    PARENT_EXPANSION_ENABLED: bool = True
    MAX_PARENT_CHARS: int = Field(default=4000, ge=200, le=32000)

    # Reliability & Circuit Breaker
    MAX_RETRIES: int = Field(default=2, ge=0, le=5)
    RETRY_BACKOFF_BASE: float = Field(default=0.05, ge=0.005, le=5.0)
    CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = Field(default=5, ge=1, le=50)
    CIRCUIT_BREAKER_RESET_SECONDS: float = Field(default=30.0, ge=1.0, le=300.0)

    # Query Guardrails
    MAX_QUERY_CHARS: int = Field(default=8000, ge=20)
    MAX_QUERIES_PER_REQUEST: int = Field(default=12, ge=1, le=50)
    LOW_CONFIDENCE_SCORE_THRESHOLD: float = Field(default=0.25, ge=-1.0, le=1.0)

    # Allowlisted dynamic filter metadata fields
    ALLOWLISTED_FILTER_FIELDS: List[str] = [
        "document_id",
        "domain",
        "subdomain",
        "department",
        "document_type",
        "classification",
        "sensitivity_level",
        "language",
        "tags",
        "effective_date",
        "expiration_date",
        "source_type",
        "section",
        "page_number",
    ]


settings = Agent8Settings()
