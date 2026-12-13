"""CSV data extractor."""
import csv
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


class CsvExtractor(BaseExtractor):
    """Extracts CSV data with automatic delimiter detection."""

    def extract(self, file_path: Path, **kwargs: Any) -> RawExtractionResult:
        logger.info("Extracting CSV file: %s", file_path.name)
        rows_list: list[str] = []
        total_chars = 0

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            sample = f.read(2048)
            f.seek(0)
            delimiter = ","
            try:
                dialect = csv.Sniffer().sniff(sample)
                delimiter = dialect.delimiter
            except Exception:
                pass

            reader = csv.reader(f, delimiter=delimiter)
            for row in reader:
                if not any(row):
                    continue
                row_str = " | ".join(c.strip() for c in row)
                rows_list.append(row_str)
                total_chars += len(row_str)

        table_content = "\n".join(rows_list)
        elements = [
            ElementReference(
                element_id=f"elem_{uuid.uuid4().hex[:12]}",
                page_number=1,
                reading_order_index=1,
                element_type=ContentElementType.TABLE,
                text=table_content,
                raw_text=table_content,
                confidence=1.0,
                properties={"delimiter": delimiter, "row_count": len(rows_list)},
            )
        ]

        page_manifest = PageManifest(
            page_number=1,
            classification="digital",
            character_count=total_chars,
            element_count=1,
            has_tables=True,
        )

        return RawExtractionResult(
            total_pages=1,
            pages=[page_manifest],
            elements=elements,
            engine_name="csv-parser",
        )

