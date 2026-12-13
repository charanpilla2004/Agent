"""Repository for Document persistence operations."""
from datetime import datetime, timezone
from typing import Any
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import DocumentModel
from multi_agent_rag.shared.common.constants import DocumentStatus, PipelineType


class DocumentRepository:
    """Async repository for FastAPI route handlers."""

    @staticmethod
    async def create(session: AsyncSession, **kwargs: Any) -> DocumentModel:
        doc = DocumentModel(**kwargs)
        session.add(doc)
        await session.flush()
        return doc

    @staticmethod
    async def get_by_id(session: AsyncSession, document_id: str, tenant_id: str | None = None) -> DocumentModel | None:
        stmt = select(DocumentModel).where(DocumentModel.id == document_id)
        if tenant_id and tenant_id != "master_admin":
            stmt = stmt.where(DocumentModel.tenant_id == tenant_id)
        result = await session.execute(stmt)
        return result.scalars().first()

    @staticmethod
    async def get_by_hash(session: AsyncSession, file_hash: str, tenant_id: str) -> DocumentModel | None:
        stmt = (
            select(DocumentModel)
            .where(
                DocumentModel.file_hash == file_hash,
                DocumentModel.tenant_id == tenant_id,
                DocumentModel.status != DocumentStatus.FAILED.value,
            )
            .order_by(DocumentModel.created_at.desc())
        )
        result = await session.execute(stmt)
        return result.scalars().first()

    @staticmethod
    async def find_duplicate(
        session: AsyncSession,
        *,
        tenant_id: str,
        file_hash: str,
        content_hash: str | None = None,
    ) -> tuple[DocumentModel | None, str | None]:
        """Checks for exact binary duplicate or normalized text content duplicate within the same tenant."""
        exact = await DocumentRepository.get_by_hash(session, file_hash=file_hash, tenant_id=tenant_id)
        if exact:
            return exact, "binary_hash"

        if not content_hash:
            return None, None

        from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import ElementModel
        from multi_agent_rag.services.agent_01_document_ingestion.app.utils.file_hash import (
            calculate_bytes_hash,
            normalize_text_for_dedup,
        )

        stmt = (
            select(DocumentModel)
            .where(
                DocumentModel.tenant_id == tenant_id,
                DocumentModel.status != DocumentStatus.FAILED.value,
            )
            .order_by(DocumentModel.created_at.desc())
        )
        candidates = list((await session.execute(stmt)).scalars().all())
        for cand in candidates:
            meta = cand.custom_metadata if isinstance(cand.custom_metadata, dict) else {}
            if meta.get("content_hash") == content_hash:
                return cand, "content_hash"

            # Fallback for previously ingested documents without stored content_hash
            if not meta.get("content_hash"):
                el_stmt = (
                    select(ElementModel.text)
                    .where(ElementModel.document_id == cand.id)
                    .order_by(ElementModel.page_number.asc(), ElementModel.reading_order_index.asc())
                )
                texts = [t for t in (await session.execute(el_stmt)).scalars().all() if t]
                if texts:
                    norm = normalize_text_for_dedup(" ".join(texts))
                    if len(norm) >= 20 and calculate_bytes_hash(norm.encode("utf-8")) == content_hash:
                        return cand, "content_hash"

        return None, None

    @staticmethod
    async def update_status(
        session: AsyncSession,
        document_id: str,
        status: DocumentStatus,
        pipeline_type: PipelineType | None = None,
        total_pages: int | None = None,
        manifest_storage_path: str | None = None,
        error_message: str | None = None,
    ) -> None:
        values: dict[str, Any] = {
            "status": status.value,
            "updated_at": datetime.now(timezone.utc),
        }
        if pipeline_type:
            values["pipeline_type"] = pipeline_type.value
        if total_pages is not None:
            values["total_pages"] = total_pages
        if manifest_storage_path:
            values["manifest_storage_path"] = manifest_storage_path
        if error_message is not None:
            values["error_message"] = error_message

        stmt = update(DocumentModel).where(DocumentModel.id == document_id).values(**values)
        await session.execute(stmt)

    @staticmethod
    async def list_documents(
        session: AsyncSession,
        tenant_id: str,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DocumentModel]:
        stmt = select(DocumentModel)
        if tenant_id != "master_admin":
            stmt = stmt.where(DocumentModel.tenant_id == tenant_id)
        if status:
            stmt = stmt.where(DocumentModel.status == status)
        stmt = stmt.order_by(DocumentModel.created_at.desc()).offset(offset).limit(limit)
        result = await session.execute(stmt)
        return list(result.scalars().all())


class SyncDocumentRepository:
    """Synchronous repository methods for Celery workers."""

    @staticmethod
    def get_by_id(session: Session, document_id: str) -> DocumentModel | None:
        stmt = select(DocumentModel).where(DocumentModel.id == document_id)
        return session.execute(stmt).scalars().first()

    @staticmethod
    def update_status(
        session: Session,
        document_id: str,
        status: DocumentStatus,
        pipeline_type: PipelineType | None = None,
        total_pages: int | None = None,
        manifest_storage_path: str | None = None,
        error_message: str | None = None,
    ) -> None:
        values: dict[str, Any] = {
            "status": status.value,
            "updated_at": datetime.now(timezone.utc),
        }
        if pipeline_type:
            values["pipeline_type"] = pipeline_type.value
        if total_pages is not None:
            values["total_pages"] = total_pages
        if manifest_storage_path:
            values["manifest_storage_path"] = manifest_storage_path
        if error_message is not None:
            values["error_message"] = error_message

        stmt = update(DocumentModel).where(DocumentModel.id == document_id).values(**values)
        session.execute(stmt)
        session.commit()

