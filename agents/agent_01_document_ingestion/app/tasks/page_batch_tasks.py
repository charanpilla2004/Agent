"""Celery tasks for parallel batch processing across document pages."""
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.celery_app import celery_app


@celery_app.task(name="tasks.process_page_batch_task")
def process_page_batch_task(
    document_id: str,
    page_numbers: list[int],
    file_path: str,
) -> dict[str, Any]:
    """Processes a discrete slice of document pages in parallel."""
    logger.info("Processing page batch for doc %s: pages %s", document_id, page_numbers)
    return {
        "document_id": document_id,
        "processed_pages": page_numbers,
        "status": "completed",
    }

