"""Celery tasks for complex tabular structure reconstruction."""
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.processors.table_processor import (
    TableProcessor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.celery_app import celery_app


@celery_app.task(name="tasks.reconstruct_table_task")
def reconstruct_table_task(
    table_id: str,
    page_number: int,
    raw_matrix: list[list[Any]],
    caption: str | None = None,
) -> dict[str, Any]:
    """Reconstructs table into markdown, HTML, and structured cells."""
    extracted = TableProcessor.process_raw_table(
        table_id=table_id,
        page_number=page_number,
        matrix=raw_matrix,
        caption=caption,
    )
    return extracted.model_dump()

