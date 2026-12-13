"""Celery tasks for executing document extraction."""
from pathlib import Path
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.core.processing_orchestrator import (
    ProcessingOrchestrator,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import (
    SyncSessionLocal,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.celery_app import celery_app


@celery_app.task(bind=True, name="tasks.process_document_task", max_retries=2, default_retry_delay=5)
def process_document_task(
    self,
    job_id: str,
    document_id: str,
    tenant_id: str,
    file_path_str: str,
    mime_type: str,
    custom_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Asynchronous worker task that drives the full ingestion lifecycle."""
    logger.info("Celery task started: job_id=%s, doc_id=%s", job_id, document_id)
    file_path = Path(file_path_str)

    orchestrator = ProcessingOrchestrator()

    with SyncSessionLocal() as session:
        try:
            manifest = orchestrator.process_document(
                db_session=session,
                job_id=job_id,
                document_id=document_id,
                tenant_id=tenant_id,
                file_path=file_path,
                mime_type=mime_type,
                custom_metadata=custom_metadata,
            )
            return {
                "status": "success",
                "document_id": document_id,
                "job_id": job_id,
                "total_pages": manifest.total_pages,
                "total_elements": len(manifest.elements),
                "manifest_path": manifest.artifacts.manifest_path,
            }
        except Exception as exc:
            logger.error("Celery worker encountered failure on doc_id %s: %s", document_id, exc)
            raise self.retry(exc=exc)

