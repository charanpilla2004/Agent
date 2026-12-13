"""Step 1: Index Job Creation & Management Repository.
Tracks indexing job lifecycles, idempotency, and progress in SQLite/relational storage.
"""
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional
import uuid

from agents.agent_04_indexing_embedding.app.config import settings
from agents.agent_04_indexing_embedding.app.schemas.job_schema import IndexingJobRecord, JobStatus

logger = logging.getLogger(__name__)


class JobRepository:
    """Manages transactional persistence for indexing jobs and state transitions."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or settings.sqlite_db_path
        self._ensure_table()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _ensure_table(self):
        conn = self._get_connection()
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS index_jobs (
                        job_id TEXT PRIMARY KEY,
                        tenant_id TEXT NOT NULL,
                        document_id TEXT NOT NULL,
                        document_version INTEGER NOT NULL DEFAULT 1,
                        index_version TEXT NOT NULL DEFAULT 'v1',
                        status TEXT NOT NULL DEFAULT 'QUEUED',
                        total_chunks INTEGER NOT NULL DEFAULT 0,
                        processed_chunks INTEGER NOT NULL DEFAULT 0,
                        failed_chunks INTEGER NOT NULL DEFAULT 0,
                        collection_name TEXT NOT NULL,
                        model_name TEXT NOT NULL,
                        dimension INTEGER NOT NULL DEFAULT 384,
                        error_message TEXT,
                        custom_metadata TEXT DEFAULT '{}',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ij_tenant_doc ON index_jobs(tenant_id, document_id);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_ij_status ON index_jobs(status);")
        finally:
            conn.close()

    def create_job(
        self,
        tenant_id: str,
        document_id: str,
        total_chunks: int,
        document_version: int = 1,
        index_version: str = "v1",
        collection_name: str = "rag_chunks_bge_small_v1",
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = 384,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IndexingJobRecord:
        """Creates a new persistent indexing job record with status QUEUED."""
        job_id = f"job_idx_{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc).isoformat()
        metadata_json = json.dumps(metadata or {})

        conn = self._get_connection()
        try:
            with conn:
                conn.execute("""
                    INSERT INTO index_jobs (
                        job_id, tenant_id, document_id, document_version,
                        index_version, status, total_chunks, processed_chunks,
                        failed_chunks, collection_name, model_name, dimension,
                        custom_metadata, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    job_id,
                    tenant_id,
                    document_id,
                    document_version,
                    index_version,
                    JobStatus.QUEUED.value,
                    total_chunks,
                    0,
                    0,
                    collection_name,
                    model_name,
                    dimension,
                    metadata_json,
                    now,
                    now,
                ))
        finally:
            conn.close()

        return IndexingJobRecord(
            job_id=job_id,
            tenant_id=tenant_id,
            document_id=document_id,
            document_version=document_version,
            index_version=index_version,
            status=JobStatus.QUEUED.value,
            total_chunks=total_chunks,
            processed_chunks=0,
            failed_chunks=0,
            collection_name=collection_name,
            model_name=model_name,
            dimension=dimension,
            created_at=now,
            updated_at=now,
            custom_metadata=metadata or {},
        )

    def get_job(self, job_id: str) -> Optional[IndexingJobRecord]:
        """Loads a job by its unique job_id."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM index_jobs WHERE job_id = ?", (job_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_record(row)
        finally:
            conn.close()

    def find_existing_job(
        self,
        tenant_id: str,
        document_id: str,
        document_version: int,
        index_version: str,
    ) -> Optional[IndexingJobRecord]:
        """Checks for existing completed or active job for idempotency."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM index_jobs
                WHERE tenant_id = ?
                  AND document_id = ?
                  AND document_version = ?
                  AND index_version = ?
                ORDER BY created_at DESC
                LIMIT 1
            """, (tenant_id, document_id, document_version, index_version))
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_record(row)
        finally:
            conn.close()

    def update_status(
        self,
        job_id: str,
        status: JobStatus,
        error_message: Optional[str] = None,
    ):
        """Updates job state transition and error metadata."""
        now = datetime.now(timezone.utc).isoformat()
        conn = self._get_connection()
        try:
            with conn:
                conn.execute("""
                    UPDATE index_jobs
                    SET status = ?, error_message = ?, updated_at = ?
                    WHERE job_id = ?
                """, (status.value, error_message, now, job_id))
        finally:
            conn.close()

    def update_progress(
        self,
        job_id: str,
        processed_chunks: int,
        failed_chunks: int = 0,
    ):
        """Atomically increments/updates chunk progress checkpoint."""
        now = datetime.now(timezone.utc).isoformat()
        conn = self._get_connection()
        try:
            with conn:
                conn.execute("""
                    UPDATE index_jobs
                    SET processed_chunks = ?, failed_chunks = ?, updated_at = ?
                    WHERE job_id = ?
                """, (processed_chunks, failed_chunks, now, job_id))
        finally:
            conn.close()

    def list_jobs(self, tenant_id: Optional[str] = None, limit: int = 50) -> List[IndexingJobRecord]:
        """Lists recent indexing jobs."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            if tenant_id:
                cursor.execute(
                    "SELECT * FROM index_jobs WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                    (tenant_id, limit),
                )
            else:
                cursor.execute("SELECT * FROM index_jobs ORDER BY created_at DESC LIMIT ?", (limit,))
            rows = cursor.fetchall()
            return [self._row_to_record(r) for r in rows]
        finally:
            conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> IndexingJobRecord:
        metadata = {}
        try:
            raw_meta = row["custom_metadata"]
            if raw_meta:
                metadata = json.loads(raw_meta)
        except Exception:
            pass

        return IndexingJobRecord(
            job_id=row["job_id"],
            tenant_id=row["tenant_id"],
            document_id=row["document_id"],
            document_version=int(row["document_version"]),
            index_version=row["index_version"],
            status=row["status"],
            total_chunks=int(row["total_chunks"]),
            processed_chunks=int(row["processed_chunks"]),
            failed_chunks=int(row["failed_chunks"]),
            collection_name=row["collection_name"],
            model_name=row["model_name"],
            dimension=int(row["dimension"]),
            error_message=row["error_message"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            custom_metadata=metadata,
        )
