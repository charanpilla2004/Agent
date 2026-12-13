"""Assembles and merges all extraction, classification, and entity telemetry into structured metadata."""
from datetime import datetime, timezone
from typing import Any, Optional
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
from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import (
    CleanedContent,
    CleanedEnrichedDocument,
    CleanedPage,
)


class MetadataBuilder:
    """Consolidates disparate pipeline stages into the canonical Agent 02 output contract."""

    @classmethod
    def build_document(
        cls,
        document_id: str,
        tenant_id: str,
        cleaned_pages: list[CleanedPage],
        classification: DocumentClassification,
        entities: list[ExtractedEntity],
        resolved_entities: list[ResolvedEntity],
        keywords: list[str],
        topics: list[str],
        summary: str,
        quality: DocumentQualityMetrics,
        relationships: Optional[list[RelationshipTriple]] = None,
        pii: Optional[PiiDetectionResult] = None,
        processing_duration_ms: float = 0.0,
    ) -> CleanedEnrichedDocument:
        """Assembles the final CleanedEnrichedDocument contract."""
        full_text = "\n\n".join(p.text for p in cleaned_pages if p.text.strip())
        word_count = len(full_text.split())
        char_count = len(full_text)
        estimated_tokens = max(1, round(char_count / 4))

        cleaned_content = CleanedContent(
            text=full_text,
            page_count=len(cleaned_pages) if cleaned_pages else 1,
            char_count=char_count,
            word_count=word_count,
            estimated_tokens=estimated_tokens,
            pages=cleaned_pages,
        )

        metadata = DocumentMetadata(
            document_id=document_id,
            tenant_id=tenant_id,
            classification=classification,
            quality=quality,
            pii=pii,
            keywords=keywords,
            topics=topics,
            summary=summary,
            executive_bullets=[s.strip() for s in summary.split(". ") if len(s.strip()) > 10][:4],
        )

        status = "COMPLETED"
        if quality.validation_status == "FAILED":
            status = "FAILED"

        return CleanedEnrichedDocument(
            document_id=document_id,
            tenant_id=tenant_id,
            status=status,
            contract_version="2.0.0",
            cleaned_content=cleaned_content,
            classification=classification,
            entities=entities,
            resolved_entities=resolved_entities,
            relationships=relationships or [],
            metadata=metadata,
            quality=quality,
            pii=pii,
            processing_duration_ms=processing_duration_ms,
        )

