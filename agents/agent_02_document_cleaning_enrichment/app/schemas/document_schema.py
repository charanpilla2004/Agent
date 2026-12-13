"""Schema definitions for input document and page structures consumed from Agent 01."""
from typing import Optional
from pydantic import BaseModel, Field


class BoundingBoxInput(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class ElementInput(BaseModel):
    element_id: str
    page_number: int
    element_type: str
    text: str
    confidence: float = 1.0
    bounding_box: Optional[BoundingBoxInput] = None


class PageInput(BaseModel):
    page_number: int
    text: str
    elements: list[ElementInput] = Field(default_factory=list)


class Agent01IngestionInput(BaseModel):
    """Input payload emitted by Agent 01 Document Ingestion microservice."""
    document_id: str
    tenant_id: str = "default_tenant"
    file_name: str
    file_hash: str
    mime_type: str = "application/pdf"
    total_pages: int = 1
    raw_storage_path: Optional[str] = None
    manifest_storage_path: Optional[str] = None
    elements: list[ElementInput] = Field(default_factory=list)
    pages: list[PageInput] = Field(default_factory=list)

