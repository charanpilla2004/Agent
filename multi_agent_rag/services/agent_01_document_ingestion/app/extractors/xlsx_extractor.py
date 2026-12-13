"""Excel spreadsheet (.xlsx) extractor."""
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


class XlsxExtractor(BaseExtractor):
    """Extracts worksheets, tabular structures, and formulas from Excel workbooks."""

    def extract(self, file_path: Path, **kwargs: Any) -> RawExtractionResult:
        logger.info("Extracting Excel workbook: %s", file_path.name)
        elements: list[ElementReference] = []
        pages_manifest: list[PageManifest] = []
        order_idx = 0

        try:
            import openpyxl
            wb = openpyxl.load_workbook(str(file_path), data_only=True, read_only=True)
            sheet_names = wb.sheetnames
            total_sheets = len(sheet_names)

            for s_idx, name in enumerate(sheet_names, start=1):
                sheet = wb[name]
                sheet_chars = 0

                # Add Sheet Title
                order_idx += 1
                elements.append(
                    ElementReference(
                        element_id=f"elem_{uuid.uuid4().hex[:12]}",
                        page_number=s_idx,
                        reading_order_index=order_idx,
                        element_type=ContentElementType.SECTION_HEADING,
                        text=f"Sheet: {name}",
                        confidence=1.0,
                    )
                )

                rows_list: list[str] = []
                for row in sheet.iter_rows(values_only=True):
                    if not any(row):
                        continue
                    row_str = " | ".join(str(cell) if cell is not None else "" for cell in row)
                    rows_list.append(row_str)

                if rows_list:
                    order_idx += 1
                    t_text = "\n".join(rows_list)
                    sheet_chars += len(t_text)
                    elements.append(
                        ElementReference(
                            element_id=f"elem_{uuid.uuid4().hex[:12]}",
                            page_number=s_idx,
                            reading_order_index=order_idx,
                            element_type=ContentElementType.TABLE,
                            text=t_text,
                            confidence=1.0,
                            properties={"sheet_name": name, "rows_count": len(rows_list)},
                        )
                    )

                pages_manifest.append(
                    PageManifest(
                        page_number=s_idx,
                        classification="digital",
                        character_count=sheet_chars,
                        element_count=len(rows_list) + 1,
                        has_tables=True,
                    )
                )

            wb.close()
            return RawExtractionResult(
                total_pages=max(total_sheets, 1),
                pages=pages_manifest,
                elements=elements,
                engine_name="openpyxl",
            )
        except Exception as e:
            logger.error("Error parsing XLSX %s: %s", file_path, e, exc_info=True)
            return RawExtractionResult(
                total_pages=1,
                pages=[PageManifest(page_number=1, classification="digital")],
                elements=[],
                engine_name="openpyxl",
            )

