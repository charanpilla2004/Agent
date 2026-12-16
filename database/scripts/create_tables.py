"""Script to create all database tables synchronously or asynchronously."""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from database.migrations import ensure_memory_schema
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import (
    sync_engine,
)


def create_all_tables():
    logger.info("Initializing relational database schema...")
    try:
        ensure_memory_schema(sync_engine)
        logger.info("Database tables and memory migrations successfully created or verified.")
    except Exception as e:
        logger.error("Failed to create database tables: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    create_all_tables()

