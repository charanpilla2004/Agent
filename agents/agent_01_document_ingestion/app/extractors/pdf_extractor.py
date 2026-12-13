"""Native PDF extractor using pdfplumber and pypdf."""
import uuid
from pathlib import Path
from typing import Any

from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.base_extractor import (
    BaseExtractor,
    RawExtractionResult,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.shared.common.constants import ContentElementType
from multi_agent_rag.shared.schemas.manifest import BoundingBox, ElementReference, PageManifest

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


class PDFExtractor(BaseExtractor):
    """Native PDF extractor extracting layout blocks, text, and tables."""

    def extract(self, file_path: Path, **kwargs: Any) -> RawExtractionResult:
        logger.info("Extracting PDF contents using native PDFExtractor: %s", file_path.name)
        elements: list[ElementReference] = []
        pages_manifest: list[PageManifest] = []
        order_idx = 0

        # Try pdfplumber
        try:
            import pdfplumber
            with pdfplumber.open(str(file_path)) as pdf:
                total_pages = len(pdf.pages)
                for page_idx, page in enumerate(pdf.pages, start=1):
                    p_width = float(page.width)
                    p_height = float(page.height)

                    text = page.extract_text() or ""
                    tables = page.extract_tables() or []

                    has_tables = len(tables) > 0
                    has_images = len(page.images) > 0

                    page_elements_count = 0

                    for t_idx, table_data in enumerate(tables):
                        order_idx += 1
                        page_elements_count += 1
                        table_rows = [" | ".join(str(cell or "").strip() for cell in row) for row in table_data if row]
                        table_md = "\n".join(table_rows)

                        elements.append(
                            ElementReference(
                                element_id=f"elem_{uuid.uuid4().hex[:12]}",
                                page_number=page_idx,
                                reading_order_index=order_idx,
                                element_type=ContentElementType.TABLE,
                                text=table_md,
                                raw_text=str(table_data),
                                confidence=0.95,
                                properties={"rows": len(table_data), "cols": len(table_data[0]) if table_data else 0},
                            )
                        )

                    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
                    for para in paragraphs:
                        order_idx += 1
                        page_elements_count += 1

                        elem_type = ContentElementType.PARAGRAPH
                        if len(para) < 80 and (para.isupper() or para.istitle()):
                            elem_type = ContentElementType.SECTION_HEADING

                        elements.append(
                            ElementReference(
                                element_id=f"elem_{uuid.uuid4().hex[:12]}",
                                page_number=page_idx,
                                reading_order_index=order_idx,
                                element_type=elem_type,
                                text=para,
                                raw_text=para,
                                confidence=0.98,
                            )
                        )

                    pages_manifest.append(
                        PageManifest(
                            page_number=page_idx,
                            classification="digital" if len(text) > 50 else "scanned",
                            width=p_width,
                            height=p_height,
                            has_tables=has_tables,
                            has_images=has_images,
                            character_count=len(text),
                            element_count=page_elements_count,
                        )
                    )

                return RawExtractionResult(
                    total_pages=total_pages,
                    pages=pages_manifest,
                    elements=elements,
                    engine_name="pdfplumber",
                )

        except ImportError:
            pass

        # Fallback to PyPDF
        if PdfReader is not None:
            try:
                logger.info("Using PyPDF parser")
                reader = PdfReader(str(file_path))
                total_pages = len(reader.pages)
                for page_idx, page in enumerate(reader.pages, start=1):
                    text = page.extract_text() or ""
                    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

                    for para in paragraphs:
                        order_idx += 1
                        elements.append(
                            ElementReference(
                                element_id=f"elem_{uuid.uuid4().hex[:12]}",
                                page_number=page_idx,
                                reading_order_index=order_idx,
                                element_type=ContentElementType.PARAGRAPH,
                                text=para,
                                confidence=0.90,
                            )
                        )

                    pages_manifest.append(
                        PageManifest(
                            page_number=page_idx,
                            classification="digital" if len(text) > 50 else "scanned",
                            character_count=len(text),
                            element_count=len(paragraphs),
                        )
                    )

                return RawExtractionResult(
                    total_pages=total_pages,
                    pages=pages_manifest,
                    elements=elements,
                    engine_name="pypdf",
                )
            except Exception as e:
                logger.warning("PyPDF extraction failed: %s", e)

        # Basic text fallback
        order_idx += 1
        elements.append(
            ElementReference(
                element_id=f"elem_{uuid.uuid4().hex[:12]}",
                page_number=1,
                reading_order_index=order_idx,
                element_type=ContentElementType.PARAGRAPH,
                text="[Document content extracted in fallback mode]",
                confidence=0.50,
            )
        )
        return RawExtractionResult(
            total_pages=1,
            pages=[PageManifest(page_number=1, classification="digital", character_count=50, element_count=1)],
            elements=elements,
            engine_name="pdf-fallback",
        )
