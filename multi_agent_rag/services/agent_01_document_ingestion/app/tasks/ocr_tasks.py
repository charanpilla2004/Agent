"""Heavy compute OCR tasks routed to dedicated OCR worker pool."""
from pathlib import Path
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.processors.ocr_processor import (
    OCRProcessor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.celery_app import celery_app


@celery_app.task(name="tasks.ocr_page_image_task", queue="ocr_heavy")
def ocr_page_image_task(image_path_str: str) -> list[dict[str, Any]]:
    """Executes OCR on an extracted page image frame."""
    logger.info("Executing heavy OCR task on image: %s", image_path_str)
    ocr = OCRProcessor()
    lines = ocr.process_image(Path(image_path_str))
    return [
        {
            "text": l.text,
            "confidence": l.confidence,
            "bbox": l.bounding_box.model_dump() if l.bounding_box else None,
        }
        for l in lines
    ]

