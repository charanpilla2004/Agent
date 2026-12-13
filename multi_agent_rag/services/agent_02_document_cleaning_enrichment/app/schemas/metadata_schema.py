"""Schema definitions for document classification, quality metrics, and PII detection."""
from typing import Optional
from pydantic import BaseModel, Field


class DocumentClassification(BaseModel):
    document_type: str = Field(..., description="Document type taxonomy: INVOICE, CONTRACT, FINANCIAL_REPORT, etc.")
    domain: str = Field(default="GENERAL", description="Domain classification: FINANCE, LEGAL, ENGINEERING, HEALTHCARE, GENERAL")
    sub_type: Optional[str] = Field(None, description="Granular sub-classification")
    confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    language: str = Field(default="en", description="Primary detected language code")
    language_confidence: float = Field(default=0.98, ge=0.0, le=1.0)


class DocumentQualityMetrics(BaseModel):
    ocr_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    noise_reduction_percentage: float = Field(default=0.0, ge=0.0, le=1.0)
    factual_consistency_score: float = Field(default=1.0, ge=0.0, le=1.0)
    content_preservation_score: float = Field(default=1.0, ge=0.0, le=1.0)
    composite_confidence_score: float = Field(default=0.95, ge=0.0, le=1.0)
    validation_status: str = Field(default="PASSED")


class PiiDetectionResult(BaseModel):
    has_pii: bool = False
    detected_types: list[str] = Field(default_factory=list)
    redacted_count: int = 0
    details: list[dict] = Field(default_factory=list)


class DocumentMetadata(BaseModel):
    """Enriched document metadata contract."""
    document_id: str
    tenant_id: str = "default_tenant"
    classification: DocumentClassification
    quality: DocumentQualityMetrics
    pii: Optional[PiiDetectionResult] = None
    keywords: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    summary: Optional[str] = None
    executive_bullets: list[str] = Field(default_factory=list)
