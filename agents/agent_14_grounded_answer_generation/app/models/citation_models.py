"""Claim-Level Citation Resolution & Provenance Models."""
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class ValidatedCitation(BaseModel):
    """Non-fabricated claim citation strictly resolved against Agent 13 evidence."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    document_name: Optional[str] = None
    page: Optional[int] = None
    section: Optional[str] = None
    document_version: Optional[int] = None
    effective_date: Optional[str] = None
    source: str = "hybrid"
    entailed_claims: List[str] = Field(default_factory=list)
    is_valid: bool = True
    citation_complete: bool = True
    validation_note: str = ""


class CitationCoverageSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_factual_claims: int = 0
    cited_supported_claims: int = 0
    invalid_citation_refs: List[str] = Field(default_factory=list)
    unentailed_citation_pairs: List[str] = Field(default_factory=list)
    coverage_ratio: float = 0.0
