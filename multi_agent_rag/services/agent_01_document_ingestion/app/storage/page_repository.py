"""Repository for Document Page metadata."""
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.page_schema import PageCreate
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import PageModel


class PageRepository:
    """Async repository for page operations."""

    @staticmethod
    async def bulk_create(session: AsyncSession, pages: list[PageCreate]) -> list[PageModel]:
        models = [PageModel(**page.model_dump()) for page in pages]
        session.add_all(models)
        await session.flush()
        return models

    @staticmethod
    async def get_by_document(session: AsyncSession, document_id: str) -> list[PageModel]:
        stmt = select(PageModel).where(PageModel.document_id == document_id).order_by(PageModel.page_number.asc())
        result = await session.execute(stmt)
        return list(result.scalars().all())


class SyncPageRepository:
    """Synchronous repository methods for Celery workers."""

    @staticmethod
    def bulk_create(session: Session, pages: list[PageCreate]) -> list[PageModel]:
        models = [PageModel(**page.model_dump()) for page in pages]
        session.add_all(models)
        session.commit()
        return models

    @staticmethod
    def get_by_document(session: Session, document_id: str) -> list[PageModel]:
        stmt = select(PageModel).where(PageModel.document_id == document_id).order_by(PageModel.page_number.asc())
        return list(session.execute(stmt).scalars().all())

