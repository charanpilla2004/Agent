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
        # 1. Commercial & Invoicing
        (EntityCategory.ORGANIZATION, EntityCategory.INVOICE_NUMBER, r"(?:issued|sent|from|vendor|supplier)", "ISSUED_INVOICE"),
        (EntityCategory.INVOICE_NUMBER, EntityCategory.ORGANIZATION, r"(?:billed\s+to|bill\s+to|client|customer|to:)", "BILLED_TO"),
        (EntityCategory.INVOICE_NUMBER, EntityCategory.MONEY, r"(?:total|amount|due|balance|subtotal|fee|cost)", "HAS_TOTAL_AMOUNT"),
        (EntityCategory.INVOICE_NUMBER, EntityCategory.DATE, r"(?:date|dated|due\s*(?:date|on)?|issued\s*on)", "HAS_INVOICE_DATE"),
        (EntityCategory.ORGANIZATION, EntityCategory.TAX_ID, r"(?:gstin|gst|pan|tax\s+id|vat|registration)", "IDENTIFIED_BY_TAX_ID"),

        # 2. Employment, Affiliation, Certification & Roles
        (EntityCategory.PERSON, EntityCategory.ORGANIZATION, r"(?:at|of|works\s+for|employed\s+by|director|manager|intern|internship|certified|completed|with|for|joined|team|designation|engineer|analyst|associate|lead|certif)", "AFFILIATED_WITH"),

        # 3. Location & Headquarters
        (EntityCategory.ORGANIZATION, EntityCategory.LOCATION, r"(?:in|at|headquartered|located|address|park|road|rd|st|street|campus|city|branch)", "LOCATED_IN"),
        (EntityCategory.PERSON, EntityCategory.LOCATION, r"(?:at|in|resident|located|address|park|road|rd|campus)", "LOCATED_IN"),
        (EntityCategory.LOCATION, EntityCategory.LOCATION, r"(?:in|near|rd|road|street|park|campus|city|district)", "LOCATED_IN"),

        # 4. Communications & Contact Grounding
        (EntityCategory.ORGANIZATION, EntityCategory.PHONE, r"(?:phone|call|tel|contact|reach|queries|questions|support|mobile|at)", "CONTACT_PHONE"),
        (EntityCategory.PERSON, EntityCategory.PHONE, r"(?:phone|call|tel|contact|reach|mobile|cell|at)", "CONTACT_PHONE"),
        (EntityCategory.ORGANIZATION, EntityCategory.EMAIL, r"(?:email|mail|contact|write|support|info|at)", "CONTACT_EMAIL"),
        (EntityCategory.PERSON, EntityCategory.EMAIL, r"(?:email|mail|contact|write|at)", "CONTACT_EMAIL"),

        # 5. Timeline & Dates
        (EntityCategory.PERSON, EntityCategory.DATE, r"(?:completed|joined|date|dated|period|on|born|during|from|until|for)", "ASSOCIATED_DATE"),
        (EntityCategory.ORGANIZATION, EntityCategory.DATE, r"(?:date|dated|founded|effective|period|during|on|year)", "ASSOCIATED_DATE"),

        # 6. Technical Stack, Products & Projects
        (EntityCategory.PERSON, EntityCategory.PRODUCT, r"(?:worked|developed|built|managed|project|created|designed|using)", "WORKED_ON"),
        (EntityCategory.ORGANIZATION, EntityCategory.PRODUCT, r"(?:produces|developed|offers|provides|platform|service|solution|project)", "OFFERS_PRODUCT"),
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

        # Step 1: Unify word-per-line OCR fragmentation into flowing sentences while preserving paragraphs
        normalized_text = re.sub(r"(?<![.!?:\n])\n(?!\n)", " ", text)
        normalized_text = re.sub(r"[ \t]+", " ", normalized_text)

        # Step 2: Split text into sentence windows for relational grounding
        raw_windows = re.split(r"(?<=[.!?])\s+|\n{2,}", normalized_text)
        windows = [w.strip() for w in raw_windows if w.strip()]

        if not windows:
            windows = [normalized_text.strip()]

        for sent in windows:
            sent_lower = sent.lower()
            # Find entities present in this sentence
            sent_entities = [e for e in entities if e.text.lower() in sent_lower]
            if len(sent_entities) < 2:
                continue

            for i, ent_a in enumerate(sent_entities):
                for ent_b in sent_entities[i + 1:]:
                    if ent_a.text.lower() == ent_b.text.lower():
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
                                            context_snippet=sent.strip()[:200],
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
                                            context_snippet=sent.strip()[:200],
                                        )
                                    )

        return triples

