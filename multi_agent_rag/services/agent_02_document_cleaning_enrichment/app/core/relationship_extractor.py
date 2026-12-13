"""Semantic Subject-Predicate-Object relationship extraction between detected document entities."""
import re
from typing import Optional
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    EntityCategory,
    ExtractedEntity,
    RelationshipTriple,
)


class RelationshipExtractor:
    """Discovers semantic relationships and assertion triples between document entities."""

    PREDICATE_RULES = [
        # (subject_cat, object_cat, regex_pattern, predicate_name)
        (EntityCategory.ORGANIZATION, EntityCategory.INVOICE_NUMBER, r"(?:issued|sent|from|vendor|supplier)", "ISSUED_INVOICE"),
        (EntityCategory.INVOICE_NUMBER, EntityCategory.ORGANIZATION, r"(?:billed\s+to|bill\s+to|client|customer|to:)", "BILLED_TO"),
        (EntityCategory.INVOICE_NUMBER, EntityCategory.MONEY, r"(?:total|amount|due|balance|subtotal)", "HAS_TOTAL_AMOUNT"),
        (EntityCategory.INVOICE_NUMBER, EntityCategory.DATE, r"(?:date|dated|due\s+date|issued\s+on)", "HAS_INVOICE_DATE"),
        (EntityCategory.ORGANIZATION, EntityCategory.TAX_ID, r"(?:gstin|gst|pan|tax\s+id|vat|registration)", "IDENTIFIED_BY_TAX_ID"),
        (EntityCategory.ORGANIZATION, EntityCategory.LOCATION, r"(?:in|at|headquartered|located|address)", "LOCATED_IN"),
        (EntityCategory.PERSON, EntityCategory.ORGANIZATION, r"(?:at|of|works\s+for|employed\s+by|director|manager)", "AFFILIATED_WITH"),
    ]

    @classmethod
    def extract_relationships(
        cls, entities: list[ExtractedEntity], text: str
    ) -> list[RelationshipTriple]:
        """Extracts relationship triples between co-occurring entities within sentences or paragraphs."""
        if not entities or not text:
            return []

        triples: list[RelationshipTriple] = []
        seen_keys: set[tuple[str, str, str]] = set()

        # Split text into sentence windows for relational grounding
        sentences = re.split(r"(?<=[.!?\n])\s+", text)

        for sent in sentences:
            sent_lower = sent.lower()
            # Find entities present in this sentence
            sent_entities = [e for e in entities if e.text.lower() in sent_lower]
            if len(sent_entities) < 2:
                continue

            for i, ent_a in enumerate(sent_entities):
                for ent_b in sent_entities[i + 1:]:
                    if ent_a.text == ent_b.text:
                        continue

                    # Check defined relationship predicates
                    for s_cat, o_cat, pattern, pred in cls.PREDICATE_RULES:
                        # Forward relation: ent_a is subject, ent_b is object
                        if ent_a.type == s_cat and ent_b.type == o_cat:
                            if re.search(pattern, sent_lower):
                                key = (ent_a.text, pred, ent_b.text)
                                if key not in seen_keys:
                                    seen_keys.add(key)
                                    triples.append(
                                        RelationshipTriple(
                                            subject=ent_a.text,
                                            subject_type=ent_a.type.value,
                                            predicate=pred,
                                            object=ent_b.text,
                                            object_type=ent_b.type.value,
                                            confidence=0.90,
                                            context_snippet=sent.strip()[:180],
                                        )
                                    )

                        # Reverse relation: ent_b is subject, ent_a is object
                        elif ent_b.type == s_cat and ent_a.type == o_cat:
                            if re.search(pattern, sent_lower):
                                key = (ent_b.text, pred, ent_a.text)
                                if key not in seen_keys:
                                    seen_keys.add(key)
                                    triples.append(
                                        RelationshipTriple(
                                            subject=ent_b.text,
                                            subject_type=ent_b.type.value,
                                            predicate=pred,
                                            object=ent_a.text,
                                            object_type=ent_a.type.value,
                                            confidence=0.90,
                                            context_snippet=sent.strip()[:180],
                                        )
                                    )

        return triples
