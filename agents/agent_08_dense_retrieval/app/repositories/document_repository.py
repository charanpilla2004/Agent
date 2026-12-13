"""Document & Parent-Child Chunk Repository for Agent 8."""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from sqlalchemy.orm import Session

from database.models import ChunkModel, DocumentMetadataRegistryModel, DocumentModel


class DocumentRepository:
    """Fetches parent/child chunks and document lifecycle state with strict tenant filtering."""

    @staticmethod
    def get_chunks_by_ids(
        db: Session,
        tenant_id: str,
        chunk_ids: Sequence[str],
        *,
        chunks_storage_dir: Optional[Path] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Loads chunks strictly for `tenant_id`, validating document active/non-deleted state."""
        unique_ids = [cid for cid in dict.fromkeys(chunk_ids) if cid]
        if not unique_ids:
            return {}

        rows = (
            db.query(ChunkModel)
            .filter(
                ChunkModel.tenant_id == tenant_id,
                ChunkModel.id.in_(unique_ids),
            )
            .all()
        )

        result: Dict[str, Dict[str, Any]] = {}
        doc_ids_needed = {r.document_id for r in rows}
        lifecycle = DocumentRepository.get_document_lifecycle_map(db, tenant_id, list(doc_ids_needed))

        for r in rows:
            doc_state = lifecycle.get(r.document_id, {})
            if not doc_state.get("is_active", True) or doc_state.get("is_deleted", False):
                continue
            result[r.id] = {
                "chunk_id": r.id,
                "document_id": r.document_id,
                "tenant_id": r.tenant_id,
                "parent_chunk_id": r.parent_chunk_id,
                "chunk_type": r.chunk_type,
                "chunk_index": r.chunk_index,
                "content": r.content,
                "contextualized_content": r.contextualized_content or r.content,
                "page_number": r.page_number,
                "section_path": r.section_path,
                "content_hash": r.content_hash,
                "custom_metadata": r.custom_metadata or {},
            }

        # Fallback to Agent 03 dual-written JSON artifacts on disk when parent chunks are not in SQLite
        missing_ids = set(unique_ids) - set(result.keys())
        if missing_ids and chunks_storage_dir is not None:
            tenant_dir = Path(chunks_storage_dir) / tenant_id
            if tenant_dir.exists():
                for json_file in tenant_dir.glob("*_chunks.json"):
                    try:
                        data = json.loads(json_file.read_text(encoding="utf-8"))
                        chunks_list = data if isinstance(data, list) else data.get("chunks", [])
                        for ch in chunks_list:
                            cid = ch.get("chunk_id") or ch.get("id")
                            if cid in missing_ids and ch.get("tenant_id", tenant_id) == tenant_id:
                                did = ch.get("document_id", "")
                                if did:
                                    doc_state = DocumentRepository.get_document_lifecycle_map(db, tenant_id, [did]).get(did, {})
                                    if not doc_state.get("is_active", True) or doc_state.get("is_deleted", False):
                                        continue
                                result[cid] = {
                                    "chunk_id": cid,
                                    "document_id": did,
                                    "tenant_id": tenant_id,
                                    "parent_chunk_id": ch.get("parent_chunk_id"),
                                    "chunk_type": ch.get("chunk_type", "parent"),
                                    "chunk_index": int(ch.get("chunk_index", 0)),
                                    "content": ch.get("content", ""),
                                    "contextualized_content": ch.get("contextualized_content") or ch.get("content", ""),
                                    "page_number": int(ch.get("page_number", 1)),
                                    "section_path": ch.get("section_path"),
                                    "content_hash": ch.get("content_hash"),
                                    "custom_metadata": ch.get("custom_metadata") or {},
                                }
                    except Exception:
                        continue

        return result

    @staticmethod
    def get_document_lifecycle_map(
        db: Session,
        tenant_id: str,
        document_ids: Sequence[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Returns active/deleted lifecycle status for documents inside `tenant_id`."""
        unique_docs = [d for d in dict.fromkeys(document_ids) if d]
        if not unique_docs:
            return {}

        docs = (
            db.query(DocumentModel)
            .filter(DocumentModel.tenant_id == tenant_id, DocumentModel.id.in_(unique_docs))
            .all()
        )
        regs = (
            db.query(DocumentMetadataRegistryModel)
            .filter(
                DocumentMetadataRegistryModel.tenant_id == tenant_id,
                DocumentMetadataRegistryModel.document_id.in_(unique_docs),
            )
            .all()
        )
        doc_by_id = {d.id: d for d in docs}
        reg_by_id = {r.document_id: r for r in regs}

        state: Dict[str, Dict[str, Any]] = {}
        for did in unique_docs:
            d = doc_by_id.get(did)
            r = reg_by_id.get(did)
            doc_status = str(getattr(d, "status", "") or "").lower()
            is_deleted = doc_status in {"deleted", "purged", "failed"}
            if r is not None:
                reg_status = str(r.processing_status or "").upper()
                is_deleted = is_deleted or reg_status in {"DELETED", "FAILED"}
                is_active = bool(r.is_active) and not is_deleted
                version = int(r.version or 1)
            else:
                is_active = not is_deleted
                version = 1
            state[did] = {
                "is_deleted": is_deleted,
                "is_active": is_active,
                "active_version": version,
                "status": doc_status or (str(r.processing_status).lower() if r else "unknown"),
            }
        return state
