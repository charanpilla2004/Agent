"""Hybrid Named Entity Recognition combining custom regex rules, spaCy NER, and normalizers."""
import re
from typing import Any, Optional
from agents.agent_02_document_cleaning_enrichment.app.core.custom_entity_extractor import (
    CustomEntityExtractor,
)
from agents.agent_02_document_cleaning_enrichment.app.core.entity_normalizer import (
    EntityNormalizer,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    EntityCategory,
    ExtractedEntity,
)


class EntityExtractor:
    """Extracts standard NER entities and enterprise business entities (Invoices, Tax IDs, Amounts)."""

    SPACY_TO_CATEGORY: dict[str, EntityCategory] = {
        "ORG": EntityCategory.ORGANIZATION,
        "PERSON": EntityCategory.PERSON,
        "GPE": EntityCategory.LOCATION,
        "LOC": EntityCategory.LOCATION,
        "DATE": EntityCategory.DATE,
        "MONEY": EntityCategory.MONEY,
        "PERCENT": EntityCategory.PERCENT,
        "PRODUCT": EntityCategory.PRODUCT,
        "LAW": EntityCategory.LAW,
        "QUANTITY": EntityCategory.QUANTITY,
    }

    def __init__(self):
        self._nlp = None
        try:
            import spacy
            self._nlp = spacy.load("en_core_web_sm")
        except Exception:
            self._nlp = None

    def extract_from_page(self, text: str, page_number: int = 1) -> list[ExtractedEntity]:
        """Extracts all entities from single page text combining custom rules and spaCy."""
        if not text:
            return []

        entities: list[ExtractedEntity] = []
        seen_spans: set[tuple[int, int]] = set()

        # 1. Custom enterprise entities (highest priority: Invoices, Tax IDs, PO numbers)
        custom_entities = CustomEntityExtractor.extract_custom_entities(text, page_number=page_number)
        for ce in custom_entities:
            EntityNormalizer.normalize_entity(ce)
            entities.append(ce)
            seen_spans.add((ce.start_char, ce.end_char))

        # 2. spaCy NER model for general persons, organizations, locations
        if self._nlp:
            try:
                doc = self._nlp(text)
                for ent in doc.ents:
                    start, end = ent.start_char, ent.end_char
                    # Skip if overlapping with high-priority custom entity
                    if any((start >= s and end <= e) or (s >= start and e <= end) for s, e in seen_spans):
                        continue

                    category = self.SPACY_TO_CATEGORY.get(ent.label_, EntityCategory.MISC)
                    clean_str = ent.text.strip()
                    if len(clean_str) > 1:
                        seen_spans.add((start, end))
                        extracted = ExtractedEntity(
                            text=clean_str,
                            type=category,
                            normalized_value=clean_str,
                            page=page_number,
                            start_char=start,
                            end_char=end,
                            confidence=0.88,
                            extraction_method="spacy_ner",
                            verified=True,
                        )
                        EntityNormalizer.normalize_entity(extracted)
                        entities.append(extracted)
            except Exception:
                pass

        # Sort entities by start character offset
        entities.sort(key=lambda e: (e.page, e.start_char))
        return entities

    def extract_from_pages(self, pages: list[dict[str, Any]]) -> list[ExtractedEntity]:
        """Extracts entities across multiple document pages."""
        all_entities: list[ExtractedEntity] = []
        for page in pages:
            p_num = page.get("page_number", 1)
            p_text = page.get("text", "")
            all_entities.extend(self.extract_from_page(p_text, page_number=p_num))
        return all_entities

