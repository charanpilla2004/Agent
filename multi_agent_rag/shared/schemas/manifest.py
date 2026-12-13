"""Standardized manifest schema delivering extracted document representation to Agent 2."""
from datetime import datetime, timezone
from typing import Any
from pydantic import BaseModel, Field

from multi_agent_rag.shared.common.constants import ContentElementType, PipelineType


class BoundingBox(BaseModel):
    """Normalized coordinates [0.0 - 1.0] or absolute points."""
    x0: float = Field(..., description="Left coordinate")
    y0: float = Field(..., description="Top coordinate")
    x1: float = Field(..., description="Right coordinate")
    y1: float = Field(..., description="Bottom coordinate")
    coordinate_system: str = Field(default="normalized", description="'normalized' or 'points'")


class ElementReference(BaseModel):
    """Universal ingested document element delivered downstream."""
    element_id: str = Field(..., description="Unique deterministic element identifier")
    page_number: int = Field(..., description="1-indexed page number")
    reading_order_index: int = Field(..., description="Sequential index in reconstructed reading flow")
    element_type: ContentElementType = Field(..., description="Classification of element")
    text: str = Field(default="", description="Normalized text representation")
    raw_text: str | None = Field(default=None, description="Original uncleaned text")
    bounding_box: BoundingBox | None = Field(default=None, description="Spatial coordinates on source page")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Extraction or OCR confidence score")
    parent_element_id: str | None = Field(default=None, description="Hierarchical heading/parent ID")
    level: int = Field(default=0, description="Hierarchy nesting level (0=root, 1=H1, etc.)")
    properties: dict[str, Any] = Field(default_factory=dict, description="Custom metadata, cell tables, latex, or image info")


class PageManifest(BaseModel):
    """Metadata and statistics for an individual page."""
    page_number: int
    classification: str = Field(..., description="scanned, digital, mixed, blank")
    width: float = Field(default=0.0)
    height: float = Field(default=0.0)
    rotation: int = Field(default=0)
    has_tables: bool = False
    has_images: bool = False
    has_ocr: bool = False
    character_count: int = 0
    element_count: int = 0
    average_ocr_confidence: float | None = None


class ExtractionQualityMetrics(BaseModel):
    """Quality and telemetry metrics from Agent 1."""
    ocr_confidence_score: float = 1.0
    extraction_duration_ms: float = 0.0
    total_characters: int = 0
    total_elements: int = 0
    total_tables: int = 0
    total_images: int = 0
    total_formulas: int = 0
    estimated_tokens: int = 0
    warnings: list[str] = Field(default_factory=list)


class StorageArtifacts(BaseModel):
    """Locations of persisted artifacts in Object Storage or File Store."""
    raw_document_path: str
    manifest_path: str
    extracted_json_path: str
    image_artifacts_dir: str | None = None
    thumbnail_path: str | None = None


class DocumentManifest(BaseModel):
    """Canonical Manifest delivered by Agent 1 to Agent 2."""
    manifest_version: str = Field(default="1.0.0")
    document_id: str
    version: int = Field(default=1)
    tenant_id: str
    file_name: str
    file_hash: str
    mime_type: str
    file_size_bytes: int
    pipeline_type: PipelineType
    primary_engine: str = Field(default="docling")
    total_pages: int
    pages: list[PageManifest] = Field(default_factory=list)
    elements: list[ElementReference] = Field(default_factory=list)
    artifacts: StorageArtifacts
    quality_metrics: ExtractionQualityMetrics = Field(default_factory=ExtractionQualityMetrics)
    custom_metadata: dict[str, Any] = Field(default_factory=dict)
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None

