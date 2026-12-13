"""Word (.docx) document extractor."""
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


class DocxExtractor(BaseExtractor):
    """Extracts structured text, headings, and tables from DOCX documents."""

    def extract(self, file_path: Path, **kwargs: Any) -> RawExtractionResult:
        logger.info("Extracting DOCX document: %s", file_path.name)
        elements: list[ElementReference] = []
        order_idx = 0
        total_chars = 0

        try:
            import docx
            doc = docx.Document(str(file_path))

            # 1. Extract paragraphs
            for p in doc.paragraphs:
                text = p.text.strip()
                if not text:
                    continue

                order_idx += 1
                total_chars += len(text)
                style_name = p.style.name.lower() if p.style else ""

                elem_type = ContentElementType.PARAGRAPH
                level = 0
                if "title" in style_name:
                    elem_type = ContentElementType.TITLE
                    level = 1
                elif "heading 1" in style_name:
                    elem_type = ContentElementType.SECTION_HEADING
                    level = 1
                elif "heading 2" in style_name:
                    elem_type = ContentElementType.SECTION_HEADING
                    level = 2
                elif "heading 3" in style_name:
                    elem_type = ContentElementType.SECTION_HEADING
                    level = 3
                elif "list" in style_name or "bullet" in style_name:
                    elem_type = ContentElementType.LIST_ITEM

                elements.append(
                    ElementReference(
                        element_id=f"elem_{uuid.uuid4().hex[:12]}",
                        page_number=1,
                        reading_order_index=order_idx,
                        element_type=elem_type,
                        text=text,
                        raw_text=text,
                        level=level,
                        confidence=1.0,
                    )
                )

            # 2. Extract tables
            for tbl in doc.tables:
                table_rows: list[str] = []
                for row in tbl.rows:
                    row_vals = [cell.text.strip() for cell in row.cells]
                    table_rows.append(" | ".join(row_vals))

                if table_rows:
                    order_idx += 1
                    t_text = "\n".join(table_rows)
                    total_chars += len(t_text)
                    elements.append(
                        ElementReference(
                            element_id=f"elem_{uuid.uuid4().hex[:12]}",
                            page_number=1,
                            reading_order_index=order_idx,
                            element_type=ContentElementType.TABLE,
                            text=t_text,
                            confidence=1.0,
                            properties={"rows": len(tbl.rows), "cols": len(tbl.columns)},
                        )
                    )

        except Exception as e:
            logger.error("Error extracting docx %s: %s", file_path, e, exc_info=True)

        page_manifest = PageManifest(
            page_number=1,
            classification="digital",
            character_count=total_chars,
            element_count=len(elements),
            has_tables=any(e.element_type == ContentElementType.TABLE for e in elements),
        )

        return RawExtractionResult(
            total_pages=1,
            pages=[page_manifest],
            elements=elements,
            engine_name="python-docx",
        )

