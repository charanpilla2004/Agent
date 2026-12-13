"""Celery tasks for asynchronous image extraction and thumbnailing."""
from pathlib import Path
from typing import Any
from PIL import Image

from multi_agent_rag.services.agent_01_document_ingestion.app.processors.image_processor import (
    ImageProcessor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.artifact_repository import (
    ArtifactRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.celery_app import celery_app


@celery_app.task(name="tasks.process_document_image_task")
def process_document_image_task(
    tenant_id: str,
    document_id: str,
    page_number: int,
    image_path_str: str,
) -> dict[str, Any]:
    """Stores image artifact, generates thumbnail, and classifies."""
    artifact_repo = ArtifactRepository()
    processor = ImageProcessor(artifact_repo)

    with Image.open(image_path_str) as img:
        res = processor.process_image(
            tenant_id=tenant_id,
            document_id=document_id,
            page_number=page_number,
            image=img,
        )
    return res.model_dump()

