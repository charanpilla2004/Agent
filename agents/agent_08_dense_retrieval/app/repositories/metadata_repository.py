"""Document & Knowledge Base Metadata Registry Repository for Agent 8 (strictly tenant-scoped)."""
from typing import Dict, List, Optional, Sequence
from sqlalchemy import func
from sqlalchemy.orm import Session

from database.models import DocumentMetadataRegistryModel, DocumentModel


class MetadataRepository:
    """Queries synchronized document & knowledge base metadata strictly within tenant_id."""

    @staticmethod
    def get_active_documents_for_tenant(
        db: Session,
        tenant_id: str,
        *,
        kb_ids: Optional[Sequence[str]] = None,
        document_ids: Optional[Sequence[str]] = None,
    ) -> List[DocumentMetadataRegistryModel]:
        query = db.query(DocumentMetadataRegistryModel).filter(
            DocumentMetadataRegistryModel.tenant_id == tenant_id,
            DocumentMetadataRegistryModel.is_active.is_(True),
            func.upper(DocumentMetadataRegistryModel.processing_status).in_(["INDEXED", "COMPLETED", "READY"]),
        )
        if kb_ids:
            query = query.filter(DocumentMetadataRegistryModel.knowledge_base_id.in_(list(kb_ids)))
        if document_ids:
            query = query.filter(DocumentMetadataRegistryModel.document_id.in_(list(document_ids)))
        return query.all()

    @staticmethod
    def get_documents_by_ids(
        db: Session,
        tenant_id: str,
        document_ids: Sequence[str],
    ) -> Dict[str, DocumentMetadataRegistryModel]:
        if not document_ids:
            return {}
        rows = (
            db.query(DocumentMetadataRegistryModel)
            .filter(
                DocumentMetadataRegistryModel.tenant_id == tenant_id,
                DocumentMetadataRegistryModel.document_id.in_(list(set(document_ids))),
            )
            .all()
        )
        return {r.document_id: r for r in rows}

    @staticmethod
    def get_latest_approved_versions(
        db: Session,
        tenant_id: str,
        document_ids: Sequence[str],
    ) -> Dict[str, int]:
        """Returns {document_id: active_version} distinguishing latest approved/active version."""
        if not document_ids:
            return {}
        rows = (
            db.query(DocumentMetadataRegistryModel)
            .filter(
                DocumentMetadataRegistryModel.tenant_id == tenant_id,
                DocumentMetadataRegistryModel.document_id.in_(list(set(document_ids))),
                DocumentMetadataRegistryModel.is_active.is_(True),
                DocumentMetadataRegistryModel.processing_status == "INDEXED",
            )
            .all()
        )
        return {r.document_id: int(r.version or 1) for r in rows}

    @staticmethod
    def resolve_collections_for_tenant(
        db: Session,
        tenant_id: str,
        kb_ids: Optional[Sequence[str]] = None,
    ) -> List[str]:
        query = db.query(DocumentMetadataRegistryModel.vector_collection).filter(
            DocumentMetadataRegistryModel.tenant_id == tenant_id,
            DocumentMetadataRegistryModel.is_active.is_(True),
        )
        if kb_ids:
            query = query.filter(DocumentMetadataRegistryModel.knowledge_base_id.in_(list(kb_ids)))
        rows = query.distinct().all()
        return [r[0] for r in rows if r and r[0]]

    @staticmethod
    def get_document_records_fallback(
        db: Session,
        tenant_id: str,
        document_ids: Sequence[str],
    ) -> Dict[str, DocumentModel]:
        if not document_ids:
            return {}
        rows = (
            db.query(DocumentModel)
            .filter(
                DocumentModel.tenant_id == tenant_id,
                DocumentModel.id.in_(list(set(document_ids))),
            )
            .all()
        )
        return {r.id: r for r in rows}
