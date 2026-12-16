"""Configuration settings for persistent conversational memory (PostgreSQL + ChromaDB)."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class MemorySettings(BaseSettings):
    """Configurable limits, thresholds, and retention policies for conversation memory."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    CONVERSATION_MEMORY_COLLECTION: str = "conversation_memory"
    RECENT_HISTORY_LIMIT: int = 10
    MEMORY_TOP_K: int = 5
    MEMORY_SIMILARITY_THRESHOLD: float = 0.25
    MEMORY_CROSS_CONVERSATION_ENABLED: bool = False
    MEMORY_CONTEXT_TOKEN_LIMIT: int = 1500
    SUMMARY_TRIGGER_MESSAGES: int = 12
    SUMMARY_RECENT_WINDOW: int = 6
    CHROMA_MAX_RETRIES: int = 2
    MEMORY_TIMEOUT_SECONDS: float = 5.0


memory_settings = MemorySettings()
