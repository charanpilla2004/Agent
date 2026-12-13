"""Database connection engine, session factories, and resilient driver management."""
import os
from pathlib import Path
from typing import Any, AsyncGenerator
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

# Default path to storage_data/ingestion.db
BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_PATH = BASE_DIR / "storage_data"
STORAGE_PATH.mkdir(parents=True, exist_ok=True)
SQLITE_DB_PATH = STORAGE_PATH / "ingestion.db"

DATABASE_SYNC_URL = os.getenv("DATABASE_SYNC_URL", f"sqlite:///{SQLITE_DB_PATH}")
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{SQLITE_DB_PATH}")
DB_POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "10"))
DB_MAX_OVERFLOW = int(os.getenv("DB_MAX_OVERFLOW", "20"))

# 1. Sync Engine setup with fallback
try:
    if "postgresql" in DATABASE_SYNC_URL:
        import psycopg2
        sync_engine = create_engine(
            DATABASE_SYNC_URL,
            pool_size=DB_POOL_SIZE,
            max_overflow=DB_MAX_OVERFLOW,
        )
    else:
        sync_engine = create_engine(
            DATABASE_SYNC_URL,
            connect_args={"check_same_thread": False, "timeout": 30} if "sqlite" in DATABASE_SYNC_URL else {},
        )
except Exception as e:
    sync_engine = create_engine(
        f"sqlite:///{SQLITE_DB_PATH}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )


@event.listens_for(sync_engine, "connect")
def _configure_sqlite_pragmas(dbapi_connection, _connection_record):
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

# 2. Setup Async Engine or Sync Adapter Bridge
has_async_driver = False
try:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    if "postgresql" in DATABASE_URL:
        import asyncpg
        async_engine = create_async_engine(
            DATABASE_URL,
            pool_size=DB_POOL_SIZE,
            max_overflow=DB_MAX_OVERFLOW,
        )
        AsyncSessionLocal = async_sessionmaker(
            bind=async_engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        has_async_driver = True
except Exception:
    pass

if not has_async_driver:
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
    """Dependency yielding a database session."""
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

