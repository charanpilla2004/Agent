"""Schemas for extracted elements (paragraphs, headings, formulas, etc.)."""
from typing import Any
from pydantic import BaseModel, Field

from multi_agent_rag.shared.common.constants import ContentElementType
from multi_agent_rag.shared.schemas.manifest import BoundingBox


class ElementCreate(BaseModel):
    """Schema for persisting an extracted document element."""
    document_id: str
    page_number: int
    element_id: str
    element_type: ContentElementType
    reading_order_index: int
    text: str
    raw_text: str | None = None
    bounding_box: BoundingBox | None = None
    confidence: float = 1.0
    parent_element_id: str | None = None
    level: int = 0
    properties: dict[str, Any] = Field(default_factory=dict)

