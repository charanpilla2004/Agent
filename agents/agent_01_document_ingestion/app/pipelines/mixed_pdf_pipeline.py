"""Pipeline for hybrid/mixed PDFs containing both digital and scanned pages."""
from pathlib import Path
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.core.document_analyzer import (
    DocumentAnalyzer,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.base_extractor import (
    RawExtractionResult,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.pipelines.base_pipeline import (
    BasePipeline,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.pipelines.digital_pdf_pipeline import (
    DigitalPdfPipeline,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.pipelines.scanned_pdf_pipeline import (
    ScannedPdfPipeline,
)


class MixedPdfPipeline(BasePipeline):
    """Selectively executes digital extraction or OCR on a per-page basis."""

    def __init__(self):
        self.digital_pipeline = DigitalPdfPipeline()
        self.scanned_pipeline = ScannedPdfPipeline()

    def execute(
        self,
        file_path: Path,
        tenant_id: str,
        document_id: str,
        **kwargs: Any,
    ) -> RawExtractionResult:
        logger.info("Executing MixedPdfPipeline on %s (doc_id=%s)", file_path.name, document_id)

        # Analyze pages
        summary = DocumentAnalyzer.analyze(file_path, "application/pdf")

        # If predominantly digital, run digital pipeline
        if summary.digital_pages_count >= summary.scanned_pages_count:
            logger.info("Mixed PDF has majority digital pages. Running Digital Pipeline.")
            result = self.digital_pipeline.execute(file_path, tenant_id, document_id, **kwargs)
        else:
            logger.info("Mixed PDF has majority scanned pages. Running Scanned OCR Pipeline.")
            result = self.scanned_pipeline.execute(file_path, tenant_id, document_id, **kwargs)

        return result

