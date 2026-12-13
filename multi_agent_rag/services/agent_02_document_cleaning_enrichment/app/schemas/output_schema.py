"""Output contract emitted by Agent 02 Document Cleaning & Enrichment."""
from typing import Any, Optional
from pydantic import BaseModel, Field, computed_field
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    ExtractedEntity,
    RelationshipTriple,
    ResolvedEntity,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    DocumentClassification,
    DocumentMetadata,
    DocumentQualityMetrics,
    PiiDetectionResult,
)


class CleanedPage(BaseModel):
    page_number: int
    text: str
    char_count: int
    word_count: int


# Backwards compatibility alias
CleanPage = CleanedPage


class CleanedContent(BaseModel):
    text: str
    page_count: int
    char_count: int
    word_count: int
    estimated_tokens: int
    pages: list[CleanedPage] = Field(default_factory=list)


class CleanedEnrichedDocument(BaseModel):
    """Complete output contract from Agent 02 Document Cleaning & Enrichment."""
    document_id: str
    tenant_id: str = "default_tenant"
    status: str = "COMPLETED"
    contract_version: str = "2.0.0"
    cleaned_content: CleanedContent
    classification: DocumentClassification
    entities: list[ExtractedEntity] = Field(default_factory=list)
    resolved_entities: list[ResolvedEntity] = Field(default_factory=list)
    relationships: list[RelationshipTriple] = Field(default_factory=list)
    metadata: DocumentMetadata
    quality: DocumentQualityMetrics
    pii: Optional[PiiDetectionResult] = None
    processing_duration_ms: float = 0.0

    @computed_field
    @property
    def keywords(self) -> list[str]:
        return self.metadata.keywords if self.metadata else []

    @computed_field
    @property
    def summary(self) -> Optional[str]:
        return self.metadata.summary if self.metadata else None


class EnrichmentHandoffPayload(BaseModel):
    """EventBus payload dispatched to Agent 03 Indexing & Embedding."""
    event_id: str
    event_type: str = "document.enrichment.completed"
    source_agent: str = "agent_02_document_cleaning_enrichment"
    target_agent: str = "agent_03_intelligent_chunking"
    document_id: str
    tenant_id: str = "default_tenant"
    document: CleanedEnrichedDocument
