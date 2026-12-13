"""HTML and Web Article content extractor."""
import uuid
from pathlib import Path
from typing import Any
from bs4 import BeautifulSoup

from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.base_extractor import (
    BaseExtractor,
    RawExtractionResult,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.shared.common.constants import ContentElementType
from multi_agent_rag.shared.schemas.manifest import ElementReference, PageManifest


class HtmlExtractor(BaseExtractor):
    """Extracts structured content, headings, and tables from HTML files."""

    def extract(self, file_path: Path, **kwargs: Any) -> RawExtractionResult:
        logger.info("Extracting HTML document: %s", file_path.name)
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            html_content = f.read()

        soup = BeautifulSoup(html_content, "html.parser")

        # Strip scripts, styles, metadata
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()

        elements: list[ElementReference] = []
        order_idx = 0
        total_chars = 0

        # Traverse body elements
        body = soup.body or soup
        for elem in body.find_all(["h1", "h2", "h3", "h4", "p", "li", "table", "pre"]):
            text = elem.get_text().strip()
            if not text:
                continue

            order_idx += 1
            total_chars += len(text)
            tag_name = elem.name.lower()

            elem_type = ContentElementType.PARAGRAPH
            level = 0
            if tag_name == "h1":
                elem_type = ContentElementType.TITLE
                level = 1
            elif tag_name in ("h2", "h3", "h4"):
                elem_type = ContentElementType.SECTION_HEADING
                level = int(tag_name[1])
            elif tag_name == "li":
                elem_type = ContentElementType.LIST_ITEM
            elif tag_name == "pre":
                elem_type = ContentElementType.CODE_BLOCK
            elif tag_name == "table":
                elem_type = ContentElementType.TABLE

            elements.append(
                ElementReference(
                    element_id=f"elem_{uuid.uuid4().hex[:12]}",
                    page_number=1,
                    reading_order_index=order_idx,
                    element_type=elem_type,
                    text=text,
                    level=level,
                    confidence=1.0,
                )
            )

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
            engine_name="beautifulsoup4",
        )

