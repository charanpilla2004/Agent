"""Configuration settings for Agent 03 Intelligent Chunking & Chunk Management."""
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    service_name: str = "agent_03_intelligent_chunking"
    service_port: int = 8003
    storage_root: Path = Path("storage_data")
    chunks_storage_path: Path = Path("storage_data/chunks")
    default_chunk_size: int = 800
    default_overlap: int = 100
    parent_chunk_size: int = 1600
    parent_overlap: int = 200
    child_chunk_size: int = 400
    child_overlap: int = 50
    min_chunk_chars: int = 15
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
