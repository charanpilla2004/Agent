"""Intelligent page classification (digital, scanned, mixed, blank)."""
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.page_schema import (
    PageClassificationResult,
)

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


class PageClassifier:
    """Classifies document pages to select the most resource-efficient extraction pipeline."""

    MIN_TEXT_CHARS_FOR_DIGITAL = 80
    HIGH_IMAGE_COVERAGE_RATIO = 0.55

    @classmethod
    def classify_pdf_page(cls, page: Any, page_number: int) -> PageClassificationResult:
        """Analyzes a PyPDF page object to determine if it is scanned, digital, or mixed."""
        try:
            if not hasattr(page, "extract_text"):
                # Fallback if page is not a PyPDF page object
                return PageClassificationResult(
                    page_number=page_number,
                    classification="digital",
                    confidence=0.8,
                    has_text_layer=True,
                    recommended_pipeline="digital_pdf",
                )

            extracted_text = page.extract_text() or ""
            char_count = len(extracted_text.strip())
            images = getattr(page, "images", [])
            image_count = len(images) if images else 0

            has_raster = image_count > 0
            has_text = char_count >= cls.MIN_TEXT_CHARS_FOR_DIGITAL

            if char_count == 0 and image_count == 0:
                classification = "blank"
                confidence = 0.95
                pipeline = "digital_pdf"
            elif has_text and not has_raster:
                classification = "digital"
                confidence = 0.98
                pipeline = "digital_pdf"
            elif not has_text and has_raster:
                classification = "scanned"
                confidence = 0.95
                pipeline = "scanned_pdf"
            elif has_text and has_raster:
                classification = "mixed"
                confidence = 0.90
                pipeline = "mixed_pdf"
            else:
                classification = "digital" if char_count > 10 else "blank"
                confidence = 0.70
                pipeline = "digital_pdf"

            return PageClassificationResult(
                page_number=page_number,
                classification=classification,
                confidence=confidence,
                has_text_layer=char_count > 0,
                has_raster_images=has_raster,
                text_density=char_count,
                recommended_pipeline=pipeline,
            )
        except Exception as e:
            logger.warning("Error classifying page %d: %s. Defaulting to digital.", page_number, e)
            return PageClassificationResult(
                page_number=page_number,
                classification="digital",
                confidence=0.5,
                has_text_layer=True,
                recommended_pipeline="digital_pdf",
            )
