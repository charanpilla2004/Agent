"""PowerPoint (.pptx) presentation extractor."""
import uuid
from pathlib import Path
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.base_extractor import (
    BaseExtractor,
    RawExtractionResult,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.shared.common.constants import ContentElementType
from multi_agent_rag.shared.schemas.manifest import ElementReference, PageManifest


class PptxExtractor(BaseExtractor):
    """Extracts text, slide titles, shapes, and tables from PowerPoint presentations."""

    def extract(self, file_path: Path, **kwargs: Any) -> RawExtractionResult:
        logger.info("Extracting PPTX presentation: %s", file_path.name)
        elements: list[ElementReference] = []
        pages_manifest: list[PageManifest] = []
        order_idx = 0

        try:
            import pptx
            prs = pptx.Presentation(str(file_path))
            total_slides = len(prs.slides)

            for slide_idx, slide in enumerate(prs.slides, start=1):
                slide_chars = 0
                slide_elems = 0
                has_tables = False

                for shape in slide.shapes:
                    if shape.has_text_frame:
                        for paragraph in shape.text_frame.paragraphs:
                            text = paragraph.text.strip()
                            if not text:
                                continue

                            order_idx += 1
                            slide_elems += 1
                            slide_chars += len(text)

                            elem_type = ContentElementType.PARAGRAPH
                            if shape == slide.shapes.title:
                                elem_type = ContentElementType.TITLE

                            elements.append(
                                ElementReference(
                                    element_id=f"elem_{uuid.uuid4().hex[:12]}",
                                    page_number=slide_idx,
                                    reading_order_index=order_idx,
                                    element_type=elem_type,
                                    text=text,
                                    confidence=1.0,
                                )
                            )

                    elif shape.has_table:
                        has_tables = True
                        table = shape.table
                        t_rows: list[str] = []
                        for row in table.rows:
                            row_vals = [cell.text.strip() for cell in row.cells]
                            t_rows.append(" | ".join(row_vals))

                        if t_rows:
                            order_idx += 1
                            slide_elems += 1
                            t_text = "\n".join(t_rows)
                            slide_chars += len(t_text)
                            elements.append(
                                ElementReference(
                                    element_id=f"elem_{uuid.uuid4().hex[:12]}",
                                    page_number=slide_idx,
                                    reading_order_index=order_idx,
                                    element_type=ContentElementType.TABLE,
                                    text=t_text,
                                    confidence=1.0,
                                )
                            )

                pages_manifest.append(
                    PageManifest(
                        page_number=slide_idx,
                        classification="digital",
                        character_count=slide_chars,
                        element_count=slide_elems,
                        has_tables=has_tables,
                    )
                )

            return RawExtractionResult(
                total_pages=max(total_slides, 1),
                pages=pages_manifest,
                elements=elements,
                engine_name="python-pptx",
            )
        except Exception as e:
            logger.error("Error parsing PPTX %s: %s", file_path, e, exc_info=True)
            return RawExtractionResult(
                total_pages=1,
                pages=[PageManifest(page_number=1, classification="digital")],
                elements=[],
                engine_name="python-pptx",
            )

