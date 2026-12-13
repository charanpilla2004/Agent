"""Script to create all database tables synchronously or asynchronously."""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import (
    Base,
    sync_engine,
)


def create_all_tables():
    logger.info("Initializing relational database schema...")
    try:
        Base.metadata.create_all(bind=sync_engine)
        logger.info("Database tables successfully created or verified.")
    except Exception as e:
        logger.error("Failed to create database tables: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    create_all_tables()

