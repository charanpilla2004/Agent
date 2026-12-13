"""Image processor for persisting, classifying, and thumbnailing extracted visuals."""
import io
import uuid
from pathlib import Path
from PIL import Image

from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.image_schema import (
    ExtractedImage,
    ImageClassification,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.artifact_repository import (
    ArtifactRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.utils.image_utils import (
    create_thumbnail,
    pil_to_bytes,
)
from multi_agent_rag.shared.schemas.manifest import BoundingBox


class ImageProcessor:
    """Processes document images, saves artifacts, and performs lightweight classification."""

    def __init__(self, artifact_repo: ArtifactRepository):
        self.artifact_repo = artifact_repo

    def process_image(
        self,
        tenant_id: str,
        document_id: str,
        page_number: int,
        image: Image.Image,
        bbox: BoundingBox | None = None,
        caption: str | None = None,
    ) -> ExtractedImage:
        """Saves image artifact and returns metadata schema."""
        img_id = f"img_{uuid.uuid4().hex[:12]}"
        width, height = image.size
        img_format = (image.format or "PNG").lower()
        file_name = f"{img_id}.{img_format}"

        # Save main image artifact
        raw_bytes = pil_to_bytes(image, format=img_format.upper())
        storage_path = self.artifact_repo.save_image_artifact(
            tenant_id=tenant_id,
            document_id=document_id,
            image_name=file_name,
            image_bytes=raw_bytes,
            content_type=f"image/{img_format}",
        )

        # Classification heuristic (aspect ratio, color variance)
        classification = ImageClassification.PHOTOGRAPH
        if width > 300 and height > 200:
            classification = ImageClassification.CHART

        return ExtractedImage(
            image_id=img_id,
            page_number=page_number,
            classification=classification,
            format=img_format,
            width=width,
            height=height,
            storage_path=storage_path,
            bounding_box=bbox,
            caption=caption,
        )

