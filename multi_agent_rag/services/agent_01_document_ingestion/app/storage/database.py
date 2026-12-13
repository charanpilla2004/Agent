"""Database models, connection factories, and resilient session management."""
import asyncio
from datetime import datetime, timezone
from typing import Any, AsyncGenerator
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, relationship, sessionmaker
from sqlalchemy.types import JSON

from multi_agent_rag.services.agent_01_document_ingestion.app.config import settings
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.shared.common.constants import DocumentStatus, PipelineType, ProcessingStage

JSON_TYPE = JSON().with_variant(JSONB, "postgresql")


class Base(DeclarativeBase):
    pass


class DocumentModel(Base):
    """Document metadata and status catalog."""
    __tablename__ = "documents"

    id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    version = Column(Integer, default=1, nullable=False)
    file_name = Column(String(255), nullable=False)
    file_hash = Column(String(64), nullable=False, index=True)
    mime_type = Column(String(100), nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    status = Column(String(32), default=DocumentStatus.RECEIVED.value, nullable=False, index=True)
    pipeline_type = Column(String(32), nullable=True)
    total_pages = Column(Integer, default=0, nullable=False)
    raw_storage_path = Column(Text, nullable=False)
    manifest_storage_path = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    custom_metadata = Column(JSON_TYPE, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    pages = relationship("PageModel", back_populates="document", cascade="all, delete-orphan")
    elements = relationship("ElementModel", back_populates="document", cascade="all, delete-orphan")
    jobs = relationship("JobModel", back_populates="document", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_doc_tenant_hash", "tenant_id", "file_hash"),
        Index("idx_doc_tenant_status", "tenant_id", "status"),
    )


class PageModel(Base):
    """Individual page extraction metadata."""
    __tablename__ = "document_pages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    page_number = Column(Integer, nullable=False)
    classification = Column(String(32), nullable=False)
    width = Column(Float, default=0.0)
    height = Column(Float, default=0.0)
    rotation = Column(Integer, default=0)
    text_content = Column(Text, default="")
    has_tables = Column(Boolean, default=False)
    has_images = Column(Boolean, default=False)
    has_ocr = Column(Boolean, default=False)
    ocr_confidence = Column(Float, nullable=True)
    properties = Column(JSON_TYPE, default=dict)

    document = relationship("DocumentModel", back_populates="pages")

    __table_args__ = (
        Index("idx_page_doc_num", "document_id", "page_number", unique=True),
    )


class ElementModel(Base):
    """Normalized content element."""
    __tablename__ = "document_elements"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    page_number = Column(Integer, nullable=False)
    element_id = Column(String(64), nullable=False, index=True)
    element_type = Column(String(32), nullable=False)
    reading_order_index = Column(Integer, nullable=False)
    text = Column(Text, default="", nullable=False)
    raw_text = Column(Text, nullable=True)
    bounding_box = Column(JSON_TYPE, nullable=True)
    confidence = Column(Float, default=1.0)
    parent_element_id = Column(String(64), nullable=True)
    level = Column(Integer, default=0)
    properties = Column(JSON_TYPE, default=dict)

    document = relationship("DocumentModel", back_populates="elements")

    __table_args__ = (
        Index("idx_elem_doc_order", "document_id", "reading_order_index"),
    )


class JobModel(Base):
    """Background processing task record."""
    __tablename__ = "processing_jobs"

    id = Column(String(64), primary_key=True, index=True)
    document_id = Column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    status = Column(String(32), default=DocumentStatus.RECEIVED.value, nullable=False)
    stage = Column(String(32), default=ProcessingStage.INGESTION.value, nullable=False)
    progress_percentage = Column(Float, default=0.0, nullable=False)
    current_step = Column(String(255), default="")
    error_message = Column(Text, nullable=True)
    execution_logs = Column(JSON_TYPE, default=list)
    step_telemetry = Column(JSON_TYPE, default=dict)
    error_details = Column(JSON_TYPE, default=dict)
    downstream_event = Column(JSON_TYPE, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    document = relationship("DocumentModel", back_populates="jobs")


class UserModel(Base):
    """User account entity for multi-tenant authentication and access control."""
    __tablename__ = "users"

    id = Column(String(64), primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    full_name = Column(String(255), nullable=True)
    hashed_password = Column(String(255), nullable=False)
    tenant_id = Column(String(64), default="default_tenant", nullable=False, index=True)
    role = Column(String(32), default="editor", nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    last_login = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("idx_user_tenant", "tenant_id", "username"),
    )



# ============================================================================
# Engine & Session Management with Resilient Driver Detection
# ============================================================================

# 1. Setup sync engine
try:
    if "postgresql" in settings.DATABASE_SYNC_URL:
        # Check if psycopg2 or pg8000 exists
        import psycopg2
        sync_engine = create_engine(
            settings.DATABASE_SYNC_URL,
            pool_size=settings.DB_POOL_SIZE,
            max_overflow=settings.DB_MAX_OVERFLOW,
        )
    else:
        sync_engine = create_engine(
            settings.DATABASE_SYNC_URL,
            connect_args={"check_same_thread": False, "timeout": 30} if "sqlite" in settings.DATABASE_SYNC_URL else {},
        )
except Exception as e:
    db_file = settings.storage_path / "ingestion.db"
    logger.warning("Postgres sync driver unavailable (%s). Falling back to SQLite: %s", e, db_file)
    sync_engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )


@event.listens_for(sync_engine, "connect")
def _configure_sqlite_pragmas_agent1(dbapi_connection, _connection_record):
    if "sqlite" in str(sync_engine.url):
        try:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.close()
        except Exception:
            pass

SyncSessionLocal = sessionmaker(
    bind=sync_engine,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)

# 2. Setup async engine or sync adapter
has_async_driver = False
try:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    if "postgresql" in settings.DATABASE_URL:
        import asyncpg
        async_engine = create_async_engine(
            settings.DATABASE_URL,
            pool_size=settings.DB_POOL_SIZE,
            max_overflow=settings.DB_MAX_OVERFLOW,
        )
        AsyncSessionLocal = async_sessionmaker(
            bind=async_engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        has_async_driver = True
except Exception as ex:
    logger.info("Native asyncpg driver not loaded (%s). Using synchronous bridge.", ex)

if not has_async_driver:
    # Synchronous adapter simulating async session for environments without asyncpg
    class AsyncSessionAdapter:
        def __init__(self, sync_session):
            self._sync = sync_session

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            if exc_type:
                self._sync.rollback()
            else:
                self._sync.commit()
            self._sync.close()

        def add(self, instance):
            self._sync.add(instance)

        def add_all(self, instances):
            self._sync.add_all(instances)

        def delete(self, instance):
            self._sync.delete(instance)

        def refresh(self, instance, *args, **kwargs):
            self._sync.refresh(instance, *args, **kwargs)

        def scalars(self, statement, *args, **kwargs):
            return self._sync.scalars(statement, *args, **kwargs)

        def scalar(self, statement, *args, **kwargs):
            return self._sync.scalar(statement, *args, **kwargs)

        @property
        def sync_session(self):
            return self._sync

        async def commit(self):
            self._sync.commit()

        async def rollback(self):
            self._sync.rollback()

        async def flush(self):
            self._sync.flush()

        async def close(self):
            self._sync.close()

        async def execute(self, statement, *args, **kwargs):
            return self._sync.execute(statement, *args, **kwargs)

    class AsyncSessionMakerAdapter:
        def __call__(self):
            return AsyncSessionAdapter(SyncSessionLocal())

    AsyncSessionLocal = AsyncSessionMakerAdapter()
    async_engine = sync_engine


async def get_db_session() -> AsyncGenerator[Any, None]:
    """Dependency yielding database session."""
    session = AsyncSessionLocal()
    try:
        if hasattr(session, "__aenter__"):
            async with session as s:
                yield s
        else:
            yield session
    except Exception:
        if hasattr(session, "rollback"):
            res = session.rollback()
            if hasattr(res, "__await__"):
                await res
        raise
    finally:
        if hasattr(session, "close"):
            res = session.close()
            if hasattr(res, "__await__"):
                await res
