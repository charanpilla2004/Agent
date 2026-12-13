"""Transforms and standardizes extracted elements into the unified canonical format."""
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.processors.text_processor import (
    TextProcessor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.transformations.cleaner import (
    DocumentCleaner,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.transformations.deduplicator import (
    Deduplicator,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.transformations.hierarchy_builder import (
    HierarchyBuilder,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.transformations.metadata_enricher import (
    MetadataEnricher,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.transformations.reading_order import (
    ReadingOrderResolver,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.transformations.validator import (
    ExtractionValidator,
)
from multi_agent_rag.shared.schemas.manifest import ElementReference, PageManifest


class DocumentNormalizer:
    """Coordinates end-to-end normalization pipeline for extracted documents."""

    @classmethod
    def normalize(
        cls,
        pages: list[PageManifest],
        elements: list[ElementReference],
        tenant_id: str,
        custom_metadata: dict[str, Any] | None = None,
    ) -> list[ElementReference]:
        """Applies comprehensive normalization, cleaning, ordering, and validation."""
        logger.info("Normalizing %d extracted elements across %d pages", len(elements), len(pages))

        # 1. Clean individual element text (ligatures, hyphens, unicode)
        for elem in elements:
            if elem.text:
                elem.text = TextProcessor.clean_text(elem.text)

        # 2. Strip headers, footers, page numbering artifacts
        cleaned = DocumentCleaner.clean(elements)

        # 3. Deduplicate redundant adjacent lines
        deduped = Deduplicator.deduplicate(cleaned)

        # 4. Resolve strictly contiguous reading order
        ordered = ReadingOrderResolver.resolve(deduped)

        # 5. Build section hierarchy and nested levels
        hierarchical = HierarchyBuilder.build_hierarchy(ordered)

        # 6. Enrich with tenant, word counts, metadata
        enriched = MetadataEnricher.enrich(hierarchical, tenant_id=tenant_id, custom_metadata=custom_metadata)

        # 7. Validate consistency and invariants
        ExtractionValidator.validate(pages, enriched)

        logger.info("Normalization complete. Resulting in %d canonical elements", len(enriched))
        return enriched

