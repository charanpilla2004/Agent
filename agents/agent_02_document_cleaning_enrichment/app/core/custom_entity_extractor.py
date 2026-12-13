"""Custom domain entity extraction for business documents, invoices, contracts, and tax identifiers."""
import re
from typing import Any, Optional
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    EntityCategory,
    ExtractedEntity,
)


class CustomEntityExtractor:
    """Specialized high-precision enterprise entity regex pattern matching."""

    # 1. Invoice Numbers
    INVOICE_PATTERN = re.compile(
        r"\b(?:(?:Invoice|Bill)\s+(?:No\.?|Number|#)?[:\s]+)?(INV[-_/][A-Z0-9/-]{3,30})\b|\b(?:Invoice|Bill)\s+(?:No\.?|Number|#)?[:\s]+([A-Z0-9/-]{3,30})\b",
        re.IGNORECASE,
    )

    # 2. Purchase Orders
    PO_PATTERN = re.compile(
        r"\b(?:(?:Purchase\s+Order|PO)\s+(?:No\.?|Number|#)?[:\s]+)?(PO[-_/][A-Z0-9/-]{3,30})\b|\b(?:Purchase\s+Order|PO)\s+(?:No\.?|Number|#)?[:\s]+([A-Z0-9/-]{3,30})\b",
        re.IGNORECASE,
    )

    # 3. Tax Identifiers (GSTIN, PAN)
    GSTIN_PATTERN = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}\b")
    PAN_PATTERN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]{1}\b")

    # 4. Dates
    DATE_PATTERNS = [
        re.compile(r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b", re.IGNORECASE),
        re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b", re.IGNORECASE),
        re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
        re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    ]

    # 5. Monetary Amounts
    MONEY_PATTERNS = [
        re.compile(r"(?:₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP)\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)(?:\s+(?:crore|lakh|million|billion))?", re.IGNORECASE),
        re.compile(r"\b(?:Total(?:\s+Amount)?|Price|Subtotal|Unit\s+Price|Salary)[:\s]+(?:₹|Rs\.?|\$)?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+)\b", re.IGNORECASE),
    ]

    # 6. Percentages
    PERCENT_PATTERN = re.compile(r"\b(\d{1,3}(?:\.\d+)?)\s*%\b")

    # 7. Organization suffixes (Enterprise Companies)
    CORP_PATTERN = re.compile(
        r"\b(?:[A-Z0-9][A-Za-z0-9&.,'-]*[^\S\r\n]+){1,6}(?i:pvt\.?\s+ltd\.?|private\s+limited|ltd\.?|limited|llp|inc\.?|corp\.?|corporation|gmbh|llc)\b"
    )

    # 8. Contextual Organization mentions (e.g. "Internship with Myblocks", "For Myblocks")
    CONTEXT_ORG_PATTERN = re.compile(
        r"\b(?:Internship\s+with|For|certified\s+by|issued\s+by)\s+([A-Z][a-zA-Z0-9]{2,30})\b",
        re.IGNORECASE,
    )

    # 9. Honorific Person names (e.g. "Mr. MG Aboorvan", "Dr. Jane Doe")
    HONORIFIC_PERSON_PATTERN = re.compile(
        r"\b(?:Mr\.?|Ms\.?|Mrs\.?|Dr\.?)\s*([A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*){1,3})\b"
    )

    # 10. Emails and Phones
    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b")
    PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}\b")

    @classmethod
    def extract_custom_entities(cls, text: str, page_number: int = 1) -> list[ExtractedEntity]:
        """Runs enterprise regex rules against page text."""
        if not text:
            return []

        entities: list[ExtractedEntity] = []
        seen_spans: set[tuple[int, int]] = set()

        def add_ent(match_text: str, category: EntityCategory, start: int, end: int, norm_val: Any = None, conf: float = 0.95):
            clean_str = match_text.strip()
            if not clean_str or (start, end) in seen_spans:
                return
            for s, e in seen_spans:
                if (start >= s and end <= e) or (s >= start and e <= end):
                    return
            seen_spans.add((start, end))
            entities.append(
                ExtractedEntity(
                    text=clean_str,
                    type=category,
                    normalized_value=norm_val or clean_str,
                    page=page_number,
                    start_char=start,
                    end_char=end,
                    confidence=conf,
                    extraction_method="custom_pattern",
                    verified=True,
                )
            )

        # 1. Invoice numbers
        for m in cls.INVOICE_PATTERN.finditer(text):
            val = m.group(1) or m.group(2)
            if val:
                s = m.start(1) if m.group(1) else m.start(2)
                e = m.end(1) if m.group(1) else m.end(2)
                add_ent(val, EntityCategory.INVOICE_NUMBER, s, e, conf=0.98)

        # 2. Purchase Orders
        for m in cls.PO_PATTERN.finditer(text):
            val = m.group(1) or m.group(2)
            if val:
                s = m.start(1) if m.group(1) else m.start(2)
                e = m.end(1) if m.group(1) else m.end(2)
                add_ent(val, EntityCategory.PURCHASE_ORDER, s, e, conf=0.96)

        # 3. Tax Identifiers
        for m in cls.GSTIN_PATTERN.finditer(text):
            add_ent(m.group(0), EntityCategory.TAX_ID, m.start(), m.end(), conf=0.99)
        for m in cls.PAN_PATTERN.finditer(text):
            add_ent(m.group(0), EntityCategory.TAX_ID, m.start(), m.end(), conf=0.95)

        # 4. Dates
        for pattern in cls.DATE_PATTERNS:
            for m in pattern.finditer(text):
                add_ent(m.group(0), EntityCategory.DATE, m.start(), m.end(), conf=0.94)

        # 5. Monetary values
        for pattern in cls.MONEY_PATTERNS:
            for m in pattern.finditer(text):
                add_ent(m.group(0), EntityCategory.MONEY, m.start(), m.end(), conf=0.92)

        # 6. Corporate legal names
        for m in cls.CORP_PATTERN.finditer(text):
            add_ent(m.group(0), EntityCategory.ORGANIZATION, m.start(), m.end(), conf=0.96)

        # 7. Contextual Organization mentions (e.g. "Internship with Myblocks", "For Myblocks")
        for m in cls.CONTEXT_ORG_PATTERN.finditer(text):
            val = m.group(1).strip()
            if val and val.lower() not in {"months", "years", "days", "date", "name", "the", "an", "a"}:
                s = m.start(1)
                e = m.end(1)
                add_ent(val, EntityCategory.ORGANIZATION, s, e, conf=0.92)

        # 8. Honorific Person names (e.g. "Mr. MG Aboorvan", "Dr. Jane Doe")
        for m in cls.HONORIFIC_PERSON_PATTERN.finditer(text):
            val = m.group(1).strip()
            s = m.start(1)
            e = m.end(1)
            add_ent(val, EntityCategory.PERSON, s, e, conf=0.95)

        # 9. Emails and Phones
        for m in cls.EMAIL_PATTERN.finditer(text):
            add_ent(m.group(0), EntityCategory.EMAIL, m.start(), m.end(), conf=0.98)
        for m in cls.PHONE_PATTERN.finditer(text):
            add_ent(m.group(0), EntityCategory.PHONE, m.start(), m.end(), conf=0.90)

        return entities

