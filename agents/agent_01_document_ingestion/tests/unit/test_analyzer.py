"""Unit tests for document analyzer and router."""
import tempfile
from pathlib import Path
from multi_agent_rag.services.agent_01_document_ingestion.app.core.document_analyzer import (
    DocumentAnalyzer,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.core.processing_router import (
    ProcessingRouter,
)
from multi_agent_rag.shared.common.constants import PipelineType


def test_analyze_image():
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        summary = DocumentAnalyzer.analyze(Path(f.name), "image/png")
        assert summary.total_pages == 1
        assert summary.is_fully_scanned is True
        pipe = ProcessingRouter.select_pipeline(summary)
        assert pipe == PipelineType.IMAGE_ONLY


def test_analyze_office_doc():
    with tempfile.NamedTemporaryFile(suffix=".docx") as f:
        summary = DocumentAnalyzer.analyze(Path(f.name), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        assert summary.total_pages == 1
        pipe = ProcessingRouter.select_pipeline(summary)
        assert pipe == PipelineType.OFFICE_DOCUMENT

