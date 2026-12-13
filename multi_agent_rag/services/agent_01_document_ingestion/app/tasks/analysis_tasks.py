"""Celery tasks for standalone document structural analysis."""
from pathlib import Path
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.core.document_analyzer import (
    DocumentAnalyzer,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.celery_app import celery_app


@celery_app.task(name="tasks.analyze_document_structure_task")
def analyze_document_structure_task(file_path_str: str, mime_type: str) -> dict[str, Any]:
    """Analyzes document pages and returns structure metrics."""
    summary = DocumentAnalyzer.analyze(Path(file_path_str), mime_type)
    return summary.model_dump()

