"""Schemas for extracted images, charts, and diagrams."""
from enum import Enum
from pydantic import BaseModel, Field
from multi_agent_rag.shared.schemas.manifest import BoundingBox


class ImageClassification(str, Enum):
    PHOTOGRAPH = "photograph"
    CHART = "chart"
    DIAGRAM = "diagram"
    FLOWCHART = "flowchart"
    LOGO = "logo"
    ICON = "icon"
    UNKNOWN = "unknown"


class ExtractedImage(BaseModel):
    """Structured representation of an extracted image or graphic."""
    image_id: str
    page_number: int
    classification: ImageClassification = ImageClassification.UNKNOWN
    format: str = "png"
    width: int
    height: int
    storage_path: str
    thumbnail_path: str | None = None
    bounding_box: BoundingBox | None = None
    caption: str | None = None
    extracted_text_ocr: str | None = None
    confidence: float = 1.0

