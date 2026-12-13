"""Batched Tenant-Scoped Document & Chunk Metadata Lookup Repository (Section 24)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set
from sqlalchemy.orm import Session

from database.models import ChunkModel, DocumentMetadataRegistryModel, DocumentModel


class DocumentRepository:
    """Single-query batched loader for verifying document versions, status & chunk provenance."""

    @staticmethod
    def fetch_document_metadata_batch(
        *,
        db_session: Optional[Session],
        tenant_id: str,
        document_ids: Set[str],
    ) -> Dict[str, Dict[str, Any]]:
        if db_session is None or not document_ids:
            return {}
        out: Dict[str, Dict[str, Any]] = {}

        docs = (
            db_session.query(DocumentModel)
            .filter(
                DocumentModel.tenant_id == tenant_id,
                DocumentModel.id.in_(list(document_ids)),
            )
            .all()
        )
        for d in docs:
            out[d.id] = {
                "document_id": d.id,
                "tenant_id": d.tenant_id,
                "version": int(d.version or 1),
                "status": str(d.status or "active"),
                "file_name": d.file_name,
                "is_revoked": str(d.status or "").lower() in {"revoked", "deleted", "archived"},
                "custom_metadata": d.custom_metadata or {},
            }

        regs = (
            db_session.query(DocumentMetadataRegistryModel)
            .filter(
                DocumentMetadataRegistryModel.tenant_id == tenant_id,
                DocumentMetadataRegistryModel.document_id.in_(list(document_ids)),
            )
            .all()
        )
        for r in regs:
            entry = out.setdefault(r.document_id, {"document_id": r.document_id, "tenant_id": r.tenant_id})
            entry.update(
                {
                    "knowledge_base_id": r.knowledge_base_id,
                    "version": int(r.version or entry.get("version") or 1),
                    "is_active": bool(r.is_active),
                    "is_revoked": (not bool(r.is_active)) or bool(entry.get("is_revoked", False)),
                    "processing_status": r.processing_status,
                }
            )
        return out

    @staticmethod
    def fetch_chunks_batch(
        *,
        db_session: Optional[Session],
        tenant_id: str,
        chunk_ids: Set[str],
    ) -> Dict[str, Dict[str, Any]]:
        if db_session is None or not chunk_ids:
            return {}
        rows = (
            db_session.query(ChunkModel)
            .filter(
                ChunkModel.tenant_id == tenant_id,
                ChunkModel.id.in_(list(chunk_ids)),
            )
            .all()
        )
        return {
            r.id: {
                "chunk_id": r.id,
                "document_id": r.document_id,
                "tenant_id": r.tenant_id,
                "page_number": r.page_number,
                "section_path": r.section_path,
                "content_hash": r.content_hash,
            }
            for r in rows
        }
