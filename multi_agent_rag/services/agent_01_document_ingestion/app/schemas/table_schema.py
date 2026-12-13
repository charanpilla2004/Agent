"""Schemas for extracted and reconstructed table structures."""
from typing import Any
from pydantic import BaseModel, Field
from multi_agent_rag.shared.schemas.manifest import BoundingBox


class TableCell(BaseModel):
    """An individual cell within an extracted table."""
    row_index: int
    col_index: int
    row_span: int = 1
    col_span: int = 1
    text: str
    is_header: bool = False
    bounding_box: BoundingBox | None = None


class ExtractedTable(BaseModel):
    """Structured representation of an extracted table."""
    table_id: str
    page_number: int
    num_rows: int
    num_cols: int
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    cells: list[TableCell] = Field(default_factory=list)
    markdown: str = ""
    html: str = ""
    bounding_box: BoundingBox | None = None
    confidence: float = 1.0
    caption: str | None = None

