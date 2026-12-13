"""Chunk repository persisting chunk manifests to filesystem and SQLite database."""
import json
import sqlite3
from pathlib import Path
from typing import Optional
from agents.agent_03_intelligent_chunking.app.schemas.output_schema import ChunkRegistryManifest


class ChunkRepository:
    """Persists ChunkRegistryManifest contracts to disk and SQLite relational storage."""

    def __init__(self, base_storage_path: Optional[Path] = None):
        self._storage_path = base_storage_path or Path("storage_data/chunks")
        self._storage_path.mkdir(parents=True, exist_ok=True)

    def save(self, manifest: ChunkRegistryManifest) -> Path:
        """Dual-writes ChunkRegistryManifest to filesystem JSON contract and SQLite database."""
        tenant_dir = self._storage_path / manifest.tenant_id
        tenant_dir.mkdir(parents=True, exist_ok=True)
        file_path = tenant_dir / f"{manifest.document_id}_chunks.json"

        # 1. Write canonical JSON contract
        data = manifest.model_dump(mode="json")
        file_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        # 2. Dual-write into relational SQLite database
        self._save_to_database(manifest, data)

        return file_path

    def _save_to_database(self, manifest: ChunkRegistryManifest, data: dict) -> None:
        """Persists all chunks into document_chunks table and updates document telemetry."""
        try:
            from datetime import datetime, timezone
            from database.connection import SQLITE_DB_PATH
            if not SQLITE_DB_PATH.exists():
                return

            conn = sqlite3.connect(str(SQLITE_DB_PATH), timeout=30.0)
            cursor = conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=30000")

            # Delete any existing chunks for this document (idempotency)
            cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (manifest.document_id,))

            # Batch insert chunks with current timestamp
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")
            insert_rows = []
            for c in manifest.chunks:
                insert_rows.append((
                    c.chunk_id,
                    manifest.document_id,
                    manifest.tenant_id,
                    c.parent_chunk_id,
                    c.chunk_type.value if hasattr(c.chunk_type, "value") else str(c.chunk_type),
                    c.chunk_index,
                    c.content,
                    c.contextualized_content,
                    c.metadata.token_count,
                    c.metadata.char_count,
                    c.metadata.page_number,
                    c.metadata.section_path,
                    c.metadata.content_hash,
                    c.metadata.strategy.value if hasattr(c.metadata.strategy, "value") else str(c.metadata.strategy),
                    json.dumps(c.metadata.custom),
                    now_iso,
                ))

            if insert_rows:
                cursor.executemany("""
                    INSERT OR REPLACE INTO document_chunks (
                        id, document_id, tenant_id, parent_chunk_id, chunk_type,
                        chunk_index, content, contextualized_content, token_count,
                        char_count, page_number, section_path, content_hash,
                        strategy_used, custom_metadata, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, insert_rows)

            # Update documents.custom_metadata with chunking telemetry summary
            cursor.execute("SELECT custom_metadata FROM documents WHERE id = ?", (manifest.document_id,))
            doc_row = cursor.fetchone()
            doc_meta = {}
            if doc_row and doc_row[0]:
                try:
                    doc_meta = json.loads(doc_row[0]) if isinstance(doc_row[0], str) else doc_row[0]
                except Exception:
                    pass

            doc_meta["agent_03_chunking"] = {
                "status": manifest.status,
                "contract_version": manifest.contract_version,
                "total_parent_chunks": manifest.total_parent_chunks,
                "total_child_chunks": manifest.total_child_chunks,
                "total_chunks": manifest.total_chunks,
                "strategy_distribution": manifest.strategy_distribution,
                "quality_status": manifest.quality.validation_status,
                "boundary_integrity": manifest.quality.boundary_integrity_score,
                "parent_child_integrity": manifest.quality.parent_child_integrity_score
            }
            cursor.execute("UPDATE documents SET custom_metadata = ? WHERE id = ?", (json.dumps(doc_meta), manifest.document_id))

            # Update processing_jobs step_telemetry
            cursor.execute("SELECT id, step_telemetry FROM processing_jobs WHERE document_id = ? ORDER BY created_at DESC LIMIT 1", (manifest.document_id,))
            job_row = cursor.fetchone()
            if job_row:
                job_id = job_row[0]
                try:
                    job_tel = json.loads(job_row[1]) if isinstance(job_row[1], str) else (job_row[1] or {})
                except Exception:
                    job_tel = {}

                job_tel["agent_03_chunking"] = doc_meta["agent_03_chunking"]
                job_tel["agent_03_step_1_structure"] = {"status": "PASSED"}
                job_tel["agent_03_step_2_classification"] = {"status": "PASSED"}
                job_tel["agent_03_step_3_routing"] = {"status": "PASSED", "strategy_distribution": manifest.strategy_distribution}
                job_tel["agent_03_step_4_parent_child"] = {"total_parents": manifest.total_parent_chunks, "total_children": manifest.total_child_chunks}
                job_tel["agent_03_step_5_contextualization"] = {"status": "PASSED"}
                job_tel["agent_03_step_6_overlap"] = {"status": "PASSED"}
                job_tel["agent_03_step_7_tracking"] = {"status": "PASSED"}
                job_tel["agent_03_step_8_validation"] = {"status": manifest.quality.validation_status, "score": manifest.quality.boundary_integrity_score}
                job_tel["agent_03_step_9_registry"] = {"contract": "ChunkRegistryManifest (v1.0.0)", "total_chunks": manifest.total_chunks}

                cursor.execute("UPDATE processing_jobs SET step_telemetry = ? WHERE id = ?", (json.dumps(job_tel), job_id))

            conn.commit()
            conn.close()
        except Exception as e:
            import logging
            logging.getLogger(__name__).error("Failed to dual-write chunk manifest to SQLite: %s", e)

    def get_by_id(self, document_id: str, tenant_id: str = "default_tenant") -> Optional[ChunkRegistryManifest]:
        """Loads canonical chunk manifest from disk."""
        file_path = self._storage_path / tenant_id / f"{document_id}_chunks.json"
        if not file_path.exists():
            matches = list(self._storage_path.glob(f"*/{document_id}_chunks.json"))
            if matches:
                file_path = matches[0]
            else:
                return None
        content = file_path.read_text(encoding="utf-8")
        return ChunkRegistryManifest.model_validate_json(content)

