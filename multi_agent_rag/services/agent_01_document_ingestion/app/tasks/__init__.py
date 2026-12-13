"""Celery tasks package."""
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.analysis_tasks import (
    analyze_document_structure_task,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.celery_app import celery_app
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.extraction_tasks import (
    process_document_task,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.finalization_tasks import (
    notify_downstream_agent_task,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.image_tasks import (
    process_document_image_task,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.ocr_tasks import (
    ocr_page_image_task,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.page_batch_tasks import (
    process_page_batch_task,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.table_tasks import (
    reconstruct_table_task,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.upload_tasks import (
    handle_uploaded_document_task,
)

__all__ = [
    "celery_app",
    "handle_uploaded_document_task",
    "analyze_document_structure_task",
    "process_document_task",
    "process_page_batch_task",
    "ocr_page_image_task",
    "reconstruct_table_task",
    "process_document_image_task",
    "notify_downstream_agent_task",
]

