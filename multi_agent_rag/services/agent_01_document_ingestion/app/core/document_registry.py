"""Document Registry for identity generation, versioning, and document registration."""
import uuid
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import DocumentModel
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.document_repository import (
    DocumentRepository,
    SyncDocumentRepository,
)
from multi_agent_rag.shared.common.constants import DocumentStatus


class DocumentRegistry:
    """Manages document unique identification, versioning, and lifecycle records."""

    @staticmethod
    def generate_document_id(tenant_id: str, file_hash: str) -> str:
        """Generates deterministic UUID5 based on tenant and file hash for version tracking."""
        namespace = uuid.NAMESPACE_DNS
        return str(uuid.uuid5(namespace, f"{tenant_id}:{file_hash}"))

    @classmethod
    async def register_document(
        cls,
        session: AsyncSession,
        tenant_id: str,
        filename: str,
        file_hash: str,
        mime_type: str,
        file_size_bytes: int,
        raw_storage_path: str,
        custom_metadata: dict | None = None,
    ) -> DocumentModel:
        """Registers a newly uploaded document, tracking version if duplicate hash exists."""
        existing = await DocumentRepository.get_by_hash(session, file_hash=file_hash, tenant_id=tenant_id)
        version = 1
        if existing:
            version = existing.version + 1
            logger.info("Found existing document with hash %s (v%d). Incrementing to v%d.", file_hash, existing.version, version)

        doc_id = str(uuid.uuid4())
        doc = await DocumentRepository.create(
            session,
            id=doc_id,
            tenant_id=tenant_id,
            version=version,
            file_name=filename,
            file_hash=file_hash,
            mime_type=mime_type,
            file_size_bytes=file_size_bytes,
            status=DocumentStatus.RECEIVED.value,
            raw_storage_path=raw_storage_path,
            custom_metadata=custom_metadata or {},
        )
        return doc

