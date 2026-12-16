"""Idempotent database schema initialization & additive column migration helpers."""
from __future__ import annotations

import logging
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from database.models import Base

logger = logging.getLogger(__name__)


def ensure_memory_schema(engine: Engine) -> None:
    """Creates missing tables and applies safe additive column/index migrations."""
    Base.metadata.create_all(bind=engine)

    inspector = inspect(engine)
    dialect_name = (engine.dialect.name or "").lower()

    if inspector.has_table("chat_messages"):
        existing_cols = {col["name"] for col in inspector.get_columns("chat_messages")}
        if "metadata" not in existing_cols:
            col_sql = "JSONB DEFAULT '{}'::jsonb" if "postgres" in dialect_name else "TEXT DEFAULT '{}'"
            with engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE chat_messages ADD COLUMN metadata {col_sql}"))
            logger.info("Applied additive migration: chat_messages.metadata")

        existing_indexes = {idx["name"] for idx in inspector.get_indexes("chat_messages")}
        if "idx_chat_msg_conv_created" not in existing_indexes:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS idx_chat_msg_conv_created "
                        "ON chat_messages (tenant_id, user_id, conversation_id, created_at)"
                    )
                )
