"""Service executing Named Entity Recognition and cross-document Entity Resolution."""
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.core.entity_extractor import (
    EntityExtractor,
)
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.core.entity_resolver import (
    EntityResolver,
)
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    ExtractedEntity,
    ResolvedEntity,
)
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.schemas.output_schema import (
    CleanPage,
)


class NERService:
    """Manages entity extraction and deduplication."""

    def __init__(self):
        self._extractor = EntityExtractor()

    def process_entities(self, pages: list[CleanPage]) -> tuple[list[ExtractedEntity], list[ResolvedEntity]]:
        """Extracts entities page-by-page and clusters them into resolved entities."""
        all_entities: list[ExtractedEntity] = []

        for p in pages:
            ents = self._extractor.extract_from_page(p.text, page_number=p.page_number)
            all_entities.extend(ents)

        resolved = EntityResolver.resolve_entities(all_entities)
        return all_entities, resolved

