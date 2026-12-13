"""Pipeline optimized for digital PDFs with native vector text and tables."""
from pathlib import Path
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.base_extractor import (
    RawExtractionResult,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.docling_extractor import (
    DoclingExtractor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.pdf_extractor import (
    PDFExtractor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.pipelines.base_pipeline import (
    BasePipeline,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.processors.layout_processor import (
    LayoutProcessor,
)


class DigitalPdfPipeline(BasePipeline):
    """Processes digital PDFs preserving vector layouts, tables, and typography."""

    def __init__(self):
        self.docling = DoclingExtractor()
        self.pdf_extractor = PDFExtractor()

    def execute(
        self,
        file_path: Path,
        tenant_id: str,
        document_id: str,
        **kwargs: Any,
    ) -> RawExtractionResult:
        logger.info("Executing DigitalPdfPipeline on %s (doc_id=%s)", file_path.name, document_id)

        # 1. Primary extraction with Docling or PDFExtractor fallback
        if self.docling.is_available:
            result = self.docling.extract(file_path, **kwargs)
        else:
            result = self.pdf_extractor.extract(file_path, **kwargs)

        # 2. Refine reading order layout
        result.elements = LayoutProcessor.reorder_elements_by_layout(result.elements)

        return result

