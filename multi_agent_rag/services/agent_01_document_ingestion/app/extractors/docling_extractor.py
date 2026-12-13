"""IBM Docling integration extractor with fallback capability."""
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


class DoclingExtractor(BaseExtractor):
    """Integrates IBM Docling for advanced layout-aware parsing and table extraction."""

    def __init__(self):
        self._docling_available = False
        try:
            from docling.document_converter import DocumentConverter
            self._converter_cls = DocumentConverter
            self._docling_available = True
            logger.info("IBM Docling parser successfully initialized")
        except ImportError:
            logger.warning("IBM Docling is not installed or unavailable in this environment. Fallback will be used.")

    @property
    def is_available(self) -> bool:
        return self._docling_available

    def extract(self, file_path: Path, **kwargs: Any) -> RawExtractionResult:
        """Parses document using Docling or falls back to PDFExtractor."""
        if not self._docling_available:
            from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.pdf_extractor import (
                PDFExtractor,
            )
            logger.info("Docling unavailable. Delegating to PDFExtractor for %s", file_path.name)
            return PDFExtractor().extract(file_path, **kwargs)

        try:
            converter = self._converter_cls()
            result = converter.convert(str(file_path))
            doc = result.document

            elements: list[ElementReference] = []
            pages_dict: dict[int, PageManifest] = {}
            order_idx = 0

            # Iterate over docling document items
            for item, _ in doc.iterate_items():
                order_idx += 1
                text = getattr(item, "text", "") or ""
                label = getattr(item, "label", "paragraph")

                # Map docling label to ContentElementType
                elem_type = ContentElementType.PARAGRAPH
                if "title" in str(label).lower():
                    elem_type = ContentElementType.TITLE
                elif "header" in str(label).lower() or "heading" in str(label).lower():
                    elem_type = ContentElementType.SECTION_HEADING
                elif "table" in str(label).lower():
                    elem_type = ContentElementType.TABLE
                elif "formula" in str(label).lower() or "equation" in str(label).lower():
                    elem_type = ContentElementType.FORMULA
                elif "caption" in str(label).lower():
                    elem_type = ContentElementType.CAPTION

                # Extract page number and provenance if present
                page_no = 1
                bbox = None
                prov = getattr(item, "prov", None)
                if prov and len(prov) > 0:
                    page_no = getattr(prov[0], "page_no", 1)
                    raw_bbox = getattr(prov[0], "bbox", None)
                    if raw_bbox:
                        bbox = BoundingBox(
                            x0=getattr(raw_bbox, "l", 0.0),
                            y0=getattr(raw_bbox, "t", 0.0),
                            x1=getattr(raw_bbox, "r", 0.0),
                            y1=getattr(raw_bbox, "b", 0.0),
                            coordinate_system="points",
                        )

                if page_no not in pages_dict:
                    pages_dict[page_no] = PageManifest(
                        page_number=page_no,
                        classification="digital",
                        element_count=0,
                        character_count=0,
                    )

                pages_dict[page_no].element_count += 1
                pages_dict[page_no].character_count += len(text)

                elements.append(
                    ElementReference(
                        element_id=f"elem_{uuid.uuid4().hex[:12]}",
                        page_number=page_no,
                        reading_order_index=order_idx,
                        element_type=elem_type,
                        text=text.strip(),
                        raw_text=text,
                        bounding_box=bbox,
                        confidence=1.0,
                    )
                )

            total_pages = max(len(pages_dict), 1)
            pages_list = sorted(pages_dict.values(), key=lambda p: p.page_number)

            return RawExtractionResult(
                total_pages=total_pages,
                pages=pages_list,
                elements=elements,
                engine_name="docling",
            )
        except Exception as e:
            logger.error("Docling conversion failed: %s. Falling back to native PDFExtractor.", e, exc_info=True)
            from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.pdf_extractor import (
                PDFExtractor,
            )
            return PDFExtractor().extract(file_path, **kwargs)

