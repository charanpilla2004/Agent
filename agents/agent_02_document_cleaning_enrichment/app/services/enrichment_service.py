"""Semantic enrichment service: NER, Entity Resolution, Relationships, Keywords, Topics, and PII."""
from typing import Any
from agents.agent_02_document_cleaning_enrichment.app.core.entity_extractor import EntityExtractor
from agents.agent_02_document_cleaning_enrichment.app.core.entity_resolver import EntityResolver
from agents.agent_02_document_cleaning_enrichment.app.core.keyword_extractor import KeywordExtractor
from agents.agent_02_document_cleaning_enrichment.app.core.pii_detector import PiiDetector
from agents.agent_02_document_cleaning_enrichment.app.core.relationship_extractor import RelationshipExtractor
from agents.agent_02_document_cleaning_enrichment.app.core.topic_extractor import TopicExtractor
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    ExtractedEntity,
    RelationshipTriple,
    ResolvedEntity,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    PiiDetectionResult,
)


class EnrichmentService:
    """Orchestrates comprehensive entity extraction, resolution, knowledge graph relations, and topic enrichment."""

    def __init__(self):
        self._extractor = EntityExtractor()

    def enrich_document(
        self, pages: list[dict[str, Any]], full_text: str
    ) -> dict[str, Any]:
        """
        Executes complete semantic enrichment pass over cleaned document pages.
        Returns:
            Dictionary containing: entities, resolved_entities, relationships, keywords, topics, pii
        """
        # 1. Named Entity Recognition across pages
        entities = self._extractor.extract_from_pages(pages)

        # 2. Entity Resolution & Clustering
        resolved = EntityResolver.resolve_entities(entities)

        # 3. Semantic Relationship Triples
        relationships = RelationshipExtractor.extract_relationships(entities, full_text)

        # 4. Salient Keyword Extraction
        keywords = KeywordExtractor.extract_keywords(full_text, max_keywords=10)

        # 5. Topic Discovery
        topics = TopicExtractor.extract_topics(full_text, max_topics=5)

        # 6. PII Detection & Audit
        pii = PiiDetector.detect_pii(full_text)

        return {
            "entities": entities,
            "resolved_entities": resolved,
            "relationships": relationships,
            "keywords": keywords,
            "topics": topics,
            "pii": pii,
        }


# Backwards compatibility alias
NERService = EnrichmentService

