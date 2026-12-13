"""Configuration settings for Agent 02 Document Cleaning & Enrichment."""
import os
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    service_name: str = "agent_02_document_cleaning_enrichment"
    service_port: int = 8002
    storage_root: Path = Path("storage_data")
    enriched_storage_path: Path = Path("storage_data/enriched")
    spacy_model: str = "en_core_web_sm"
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()

