"""Backwards compatibility bridge for input_schema."""
from agents.agent_02_document_cleaning_enrichment.app.schemas.document_schema import (
    Agent01IngestionInput,
    BoundingBoxInput,
    ElementInput,
    PageInput,
)

__all__ = ["Agent01IngestionInput", "BoundingBoxInput", "ElementInput", "PageInput"]

