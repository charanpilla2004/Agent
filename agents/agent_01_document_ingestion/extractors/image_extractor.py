"""Image file extractor extracting metadata, dimensions, and EXIF."""
import uuid
from pathlib import Path
from typing import Any
from PIL import Image

from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.base_extractor import (
    BaseExtractor,
    RawExtractionResult,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.shared.common.constants import ContentElementType
from multi_agent_rag.shared.schemas.manifest import BoundingBox, ElementReference, PageManifest


class ImageExtractor(BaseExtractor):
    """Extracts metadata and structures from standalone image files."""

    def extract(self, file_path: Path, **kwargs: Any) -> RawExtractionResult:
        logger.info("Extracting image metadata: %s", file_path.name)
        with Image.open(file_path) as img:
            width, height = img.size
            img_format = img.format or "PNG"

        elem = ElementReference(
            element_id=f"elem_{uuid.uuid4().hex[:12]}",
            page_number=1,
            reading_order_index=1,
            element_type=ContentElementType.IMAGE,
            text="",
            bounding_box=BoundingBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
            confidence=1.0,
            properties={"width": width, "height": height, "format": img_format},
        )

        page_manifest = PageManifest(
            page_number=1,
            classification="scanned",
            width=float(width),
            height=float(height),
            has_images=True,
            element_count=1,
        )

        return RawExtractionResult(
            total_pages=1,
            pages=[page_manifest],
            elements=[elem],
            engine_name="pillow",
        )

