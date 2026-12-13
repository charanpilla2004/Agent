"""Schemas for individual document pages and classification properties."""
from typing import Any
from pydantic import BaseModel, Field


class PageClassificationResult(BaseModel):
    """Classification analysis for an individual page."""
    page_number: int
    classification: str = Field(..., description="'digital', 'scanned', 'mixed', or 'blank'")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    has_text_layer: bool = False
    has_raster_images: bool = False
    has_vector_graphics: bool = False
    image_coverage_ratio: float = 0.0
    text_density: float = 0.0
    recommended_pipeline: str = "docling"


class PageCreate(BaseModel):
    """Schema to register a page in the repository."""
    document_id: str
    page_number: int
    classification: str
    width: float = 0.0
    height: float = 0.0
    rotation: int = 0
    text_content: str = ""
    has_tables: bool = False
    has_images: bool = False
    has_ocr: bool = False
    ocr_confidence: float | None = None
    properties: dict[str, Any] = Field(default_factory=dict)

