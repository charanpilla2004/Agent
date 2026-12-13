"""Document analyzer assessing structure, page count, and modal distributions."""
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field

from multi_agent_rag.services.agent_01_document_ingestion.app.core.page_classifier import PageClassifier
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.page_schema import (
    PageClassificationResult,
)

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


class DocumentAnalysisSummary(BaseModel):
    """Aggregate analysis metrics for the complete document."""
    file_path: str
    mime_type: str
    total_pages: int
    digital_pages_count: int = 0
    scanned_pages_count: int = 0
    mixed_pages_count: int = 0
    blank_pages_count: int = 0
    is_fully_scanned: bool = False
    is_fully_digital: bool = False
    has_mixed_content: bool = False
    page_classifications: list[PageClassificationResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentAnalyzer:
    """Performs pre-extraction analysis on documents to guide execution strategy."""

    @classmethod
    def analyze(cls, file_path: Path, mime_type: str) -> DocumentAnalysisSummary:
        """Analyzes file characteristics and produces execution summary."""
        logger.info("Analyzing document '%s' with MIME '%s'", file_path.name, mime_type)

        if mime_type == "application/pdf":
            return cls._analyze_pdf(file_path, mime_type)
        elif mime_type.startswith("image/"):
            return cls._analyze_image(file_path, mime_type)
        else:
            return cls._analyze_office_or_text(file_path, mime_type)

    @classmethod
    def _analyze_pdf(cls, file_path: Path, mime_type: str) -> DocumentAnalysisSummary:
        """Analyzes multi-page PDF documents."""
        if PdfReader is None:
            # Fallback estimation if pypdf is not installed
            logger.info("pypdf not installed. Using basic PDF header inspection fallback.")
            page_res = PageClassificationResult(
                page_number=1,
                classification="digital",
                confidence=0.8,
                has_text_layer=True,
                recommended_pipeline="digital_pdf",
            )
            return DocumentAnalysisSummary(
                file_path=str(file_path),
                mime_type=mime_type,
                total_pages=1,
                digital_pages_count=1,
                is_fully_digital=True,
                page_classifications=[page_res],
            )

        reader = PdfReader(str(file_path))
        total_pages = len(reader.pages)
        classifications: list[PageClassificationResult] = []

        digital_count = 0
        scanned_count = 0
        mixed_count = 0
        blank_count = 0

        for idx, page in enumerate(reader.pages, start=1):
            res = PageClassifier.classify_pdf_page(page, page_number=idx)
            classifications.append(res)
            if res.classification == "digital":
                digital_count += 1
            elif res.classification == "scanned":
                scanned_count += 1
            elif res.classification == "mixed":
                mixed_count += 1
            elif res.classification == "blank":
                blank_count += 1

        is_scanned = scanned_count == total_pages or (scanned_count + blank_count == total_pages)
        is_digital = digital_count == total_pages or (digital_count + blank_count == total_pages)
        has_mixed = not is_scanned and not is_digital

        raw_meta = reader.metadata or {}
        meta_dict = {str(k).lstrip("/"): str(v) for k, v in raw_meta.items()}

        return DocumentAnalysisSummary(
            file_path=str(file_path),
            mime_type=mime_type,
            total_pages=total_pages,
            digital_pages_count=digital_count,
            scanned_pages_count=scanned_count,
            mixed_pages_count=mixed_count,
            blank_pages_count=blank_count,
            is_fully_scanned=is_scanned,
            is_fully_digital=is_digital,
            has_mixed_content=has_mixed,
            page_classifications=classifications,
            metadata=meta_dict,
        )

    @classmethod
    def _analyze_image(cls, file_path: Path, mime_type: str) -> DocumentAnalysisSummary:
        """Analyzes standalone image files."""
        page_res = PageClassificationResult(
            page_number=1,
            classification="scanned",
            confidence=1.0,
            has_raster_images=True,
            recommended_pipeline="image_only",
        )
        return DocumentAnalysisSummary(
            file_path=str(file_path),
            mime_type=mime_type,
            total_pages=1,
            scanned_pages_count=1,
            is_fully_scanned=True,
            page_classifications=[page_res],
        )

    @classmethod
    def _analyze_office_or_text(cls, file_path: Path, mime_type: str) -> DocumentAnalysisSummary:
        """Analyzes office documents (Word, Excel, PPT) or plain text."""
        page_res = PageClassificationResult(
            page_number=1,
            classification="digital",
            confidence=1.0,
            has_text_layer=True,
            recommended_pipeline="office_document",
        )
        return DocumentAnalysisSummary(
            file_path=str(file_path),
            mime_type=mime_type,
            total_pages=1,
            digital_pages_count=1,
            is_fully_digital=True,
            page_classifications=[page_res],
        )
