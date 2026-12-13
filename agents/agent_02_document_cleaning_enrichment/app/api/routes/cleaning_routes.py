"""API endpoints for text normalization and boilerplate removal."""
from typing import Any
from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from agents.agent_02_document_cleaning_enrichment.app.schemas.document_schema import (
    PageInput,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import (
    CleanedPage,
)
from agents.agent_02_document_cleaning_enrichment.app.services.cleaning_service import (
    CleaningService,
)

router = APIRouter(prefix="/cleaning", tags=["Text Cleaning & Scrubbing"])


class TextCleanRequest(BaseModel):
    text: str = Field(..., description="Raw text with excessive whitespace or noise")


class TextCleanResponse(BaseModel):
    cleaned_text: str
    original_length: int
    cleaned_length: int


class PagesCleanRequest(BaseModel):
    pages: list[PageInput]


@router.post("/text", response_model=TextCleanResponse, summary="Normalize and Clean Raw Text String")
async def clean_raw_text(req: TextCleanRequest):
    """Applies whitespace, unicode, and OCR noise removal to single text blob."""
    cleaned = CleaningService.clean_text_block(req.text)
    return TextCleanResponse(
        cleaned_text=cleaned,
        original_length=len(req.text),
        cleaned_length=len(cleaned),
    )


@router.post("/pages", response_model=list[CleanedPage], summary="Strip Headers, Footers and Normalize Pages")
async def clean_document_pages(req: PagesCleanRequest):
    """Executes multi-page header/footer frequency detection and normalization."""
    pages_dict = [{"page_number": p.page_number, "text": p.text} for p in req.pages]
    cleaned_pages, _ = CleaningService.clean_document_pages(pages_dict)
    return cleaned_pages

