"""Celery tasks triggered following file upload."""
from pathlib import Path
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.celery_app import celery_app
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.extraction_tasks import (
    process_document_task,
)


@celery_app.task(name="tasks.handle_uploaded_document_task")
def handle_uploaded_document_task(
    job_id: str,
    document_id: str,
    tenant_id: str,
    file_path: str,
    mime_type: str,
) -> str:
    """Dispatches document to main extraction task pipeline."""
    logger.info("Handling uploaded document in task queue: %s", document_id)
    process_document_task.delay(
        job_id=job_id,
        document_id=document_id,
        tenant_id=tenant_id,
        file_path_str=file_path,
        mime_type=mime_type,
    )
    return job_id

