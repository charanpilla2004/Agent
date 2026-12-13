"""Pipeline for standalone image files (PNG, JPG, TIFF, etc.)."""
import uuid
from pathlib import Path
from typing import Any
from PIL import Image

from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.base_extractor import (
    RawExtractionResult,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.pipelines.base_pipeline import (
    BasePipeline,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.processors.image_processor import (
    ImageProcessor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.processors.ocr_processor import (
    OCRProcessor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.artifact_repository import (
    ArtifactRepository,
)
from multi_agent_rag.shared.common.constants import ContentElementType
from multi_agent_rag.shared.schemas.manifest import ElementReference, PageManifest


class ImagePipeline(BasePipeline):
    """Processes standalone images, saves them to artifact storage, and applies OCR."""

    def __init__(self, artifact_repo: ArtifactRepository | None = None):
        self.artifact_repo = artifact_repo or ArtifactRepository()
        self.image_processor = ImageProcessor(self.artifact_repo)
        self.ocr_processor = OCRProcessor()

    def execute(
        self,
        file_path: Path,
        tenant_id: str,
        document_id: str,
        **kwargs: Any,
    ) -> RawExtractionResult:
        logger.info("Executing ImagePipeline on %s (doc_id=%s)", file_path.name, document_id)
        elements: list[ElementReference] = []

        with Image.open(file_path) as img:
            w, h = img.size
            # 1. Process and store image artifact
            extracted_img = self.image_processor.process_image(
                tenant_id=tenant_id,
                document_id=document_id,
                page_number=1,
                image=img,
            )

            # 2. Run OCR
            ocr_lines = self.ocr_processor.process_image(img)

        order_idx = 0
        total_chars = 0
        confidences = []

        # Add image element
        order_idx += 1
        elements.append(
            ElementReference(
                element_id=extracted_img.image_id,
                page_number=1,
                reading_order_index=order_idx,
                element_type=ContentElementType.IMAGE,
                text="",
                confidence=1.0,
                properties={
                    "storage_path": extracted_img.storage_path,
                    "classification": extracted_img.classification.value,
                    "width": w,
                    "height": h,
                },
            )
        )

        for line in ocr_lines:
            order_idx += 1
            total_chars += len(line.text)
            confidences.append(line.confidence)
            elements.append(
                ElementReference(
                    element_id=f"elem_{uuid.uuid4().hex[:12]}",
                    page_number=1,
                    reading_order_index=order_idx,
                    element_type=ContentElementType.PARAGRAPH,
                    text=line.text,
                    raw_text=line.text,
                    bounding_box=line.bounding_box,
                    confidence=line.confidence,
                )
            )

        avg_conf = sum(confidences) / len(confidences) if confidences else 1.0

        page_manifest = PageManifest(
            page_number=1,
            classification="scanned",
            width=float(w),
            height=float(h),
            has_images=True,
            has_ocr=len(ocr_lines) > 0,
            character_count=total_chars,
            element_count=len(elements),
            average_ocr_confidence=round(avg_conf, 3),
        )

        return RawExtractionResult(
            total_pages=1,
            pages=[page_manifest],
            elements=elements,
            engine_name="image-pipeline",
        )

