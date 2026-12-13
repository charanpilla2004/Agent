"""Configuration settings for Agent 04 Vector Indexing & Hybrid Search (ChromaDB)."""
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_name: str = "agent_04_indexing_embedding"
    service_port: int = 8004
    storage_root: Path = Path("storage_data")
    indexes_storage_path: Path = Path("storage_data/indexes")
    chroma_storage_path: Path = Path("storage_data/chroma")
    sqlite_db_path: Path = Path("storage_data/ingestion.db")

    collection_name: str = "rag_chunks_bge_small_v1"
    sparse_collection_name: str = "rag_sparse_bm25"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    batch_size: int = 32
    max_input_tokens: int = 512
    index_version: str = "v1"

    chroma_host: Optional[str] = None
    chroma_port: Optional[int] = None

    status: str = "active"
    log_level: str = "INFO"


settings = Settings()
