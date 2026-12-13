"""Repository for extracted document content elements."""
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.element_schema import ElementCreate
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import ElementModel


class ElementRepository:
    """Async operations on elements."""

    @staticmethod
    async def bulk_create(session: AsyncSession, elements: list[ElementCreate]) -> list[ElementModel]:
        models = [
            ElementModel(
                document_id=e.document_id,
                page_number=e.page_number,
                element_id=e.element_id,
                element_type=e.element_type.value,
                reading_order_index=e.reading_order_index,
                text=e.text,
                raw_text=e.raw_text,
                bounding_box=e.bounding_box.model_dump() if e.bounding_box else None,
                confidence=e.confidence,
                parent_element_id=e.parent_element_id,
                level=e.level,
                properties=e.properties,
            )
            for e in elements
        ]
        session.add_all(models)
        await session.flush()
        return models

    @staticmethod
    async def get_by_document(session: AsyncSession, document_id: str) -> list[ElementModel]:
        stmt = select(ElementModel).where(ElementModel.document_id == document_id).order_by(ElementModel.reading_order_index.asc())
        result = await session.execute(stmt)
        return list(result.scalars().all())


class SyncElementRepository:
    """Synchronous operations for Celery tasks."""

    @staticmethod
    def bulk_create(session: Session, elements: list[ElementCreate]) -> list[ElementModel]:
        models = [
            ElementModel(
                document_id=e.document_id,
                page_number=e.page_number,
                element_id=e.element_id,
                element_type=e.element_type.value if hasattr(e.element_type, "value") else str(e.element_type),
                reading_order_index=e.reading_order_index,
                text=e.text,
                raw_text=e.raw_text,
                bounding_box=e.bounding_box.model_dump() if e.bounding_box else None,
                confidence=e.confidence,
                parent_element_id=e.parent_element_id,
                level=e.level,
                properties=e.properties,
            )
            for e in elements
        ]
        session.add_all(models)
        session.commit()
        return models

    @staticmethod
    def get_by_document(session: Session, document_id: str) -> list[ElementModel]:
        stmt = select(ElementModel).where(ElementModel.document_id == document_id).order_by(ElementModel.reading_order_index.asc())
        return list(session.execute(stmt).scalars().all())

