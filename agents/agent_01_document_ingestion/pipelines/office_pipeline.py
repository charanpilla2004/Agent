"""Pipeline for office documents (Word, Excel, PowerPoint, CSV, HTML)."""
from pathlib import Path
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.base_extractor import (
    RawExtractionResult,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.csv_extractor import (
    CsvExtractor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.docx_extractor import (
    DocxExtractor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.html_extractor import (
    HtmlExtractor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.pptx_extractor import (
    PptxExtractor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.xlsx_extractor import (
    XlsxExtractor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.pipelines.base_pipeline import (
    BasePipeline,
)


class OfficePipeline(BasePipeline):
    """Dispatches office documents to specialized structured format extractors."""

    def __init__(self):
        self.docx_extractor = DocxExtractor()
        self.pptx_extractor = PptxExtractor()
        self.xlsx_extractor = XlsxExtractor()
        self.csv_extractor = CsvExtractor()
        self.html_extractor = HtmlExtractor()

    def execute(
        self,
        file_path: Path,
        tenant_id: str,
        document_id: str,
        **kwargs: Any,
    ) -> RawExtractionResult:
        logger.info("Executing OfficePipeline on %s (doc_id=%s)", file_path.name, document_id)
        ext = file_path.suffix.lower()

        if ext in (".docx", ".doc"):
            return self.docx_extractor.extract(file_path, **kwargs)
        elif ext in (".pptx", ".ppt"):
            return self.pptx_extractor.extract(file_path, **kwargs)
        elif ext in (".xlsx", ".xls"):
            return self.xlsx_extractor.extract(file_path, **kwargs)
        elif ext == ".csv":
            return self.csv_extractor.extract(file_path, **kwargs)
        elif ext in (".html", ".htm"):
            return self.html_extractor.extract(file_path, **kwargs)

        # Fallback to plain text
        from multi_agent_rag.shared.common.constants import ContentElementType
        from multi_agent_rag.shared.schemas.manifest import ElementReference, PageManifest
        import uuid

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()

        elem = ElementReference(
            element_id=f"elem_{uuid.uuid4().hex[:12]}",
            page_number=1,
            reading_order_index=1,
            element_type=ContentElementType.PARAGRAPH,
            text=text,
            confidence=1.0,
        )
        page = PageManifest(
            page_number=1,
            classification="digital",
            character_count=len(text),
            element_count=1,
        )
        return RawExtractionResult(
            total_pages=1,
            pages=[page],
            elements=[elem],
            engine_name="plain-text",
        )

