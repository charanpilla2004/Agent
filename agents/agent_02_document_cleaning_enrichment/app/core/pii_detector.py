"""Personally Identifiable Information (PII) detection, auditing, and redaction."""
import re
from typing import Optional
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    PiiDetectionResult,
)


class PiiDetector:
    """Detects and redacts sensitive PII: SSN, Credit Cards, Emails, Phone Numbers."""

    SSN_PATTERN = re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b")
    PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
    CREDIT_CARD_PATTERN = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{15,16}\b")

    @classmethod
    def luhn_check(cls, card_num: str) -> bool:
        """Verifies if a credit card number passes Luhn's algorithm."""
        digits = [int(c) for c in re.sub(r"\D", "", card_num)]
        if len(digits) < 13 or len(digits) > 19:
            return False
        total = 0
        reverse_digits = digits[::-1]
        for i, digit in enumerate(reverse_digits):
            if i % 2 == 1:
                doubled = digit * 2
                total += doubled - 9 if doubled > 9 else doubled
            else:
                total += digit
        return total % 10 == 0

    @classmethod
    def detect_pii(cls, text: str) -> PiiDetectionResult:
        """Audits text and returns detailed PiiDetectionResult."""
        if not text:
            return PiiDetectionResult(has_pii=False, detected_types=[], redacted_count=0)

        detected_types: set[str] = set()
        details: list[dict] = []
        count = 0

        # SSN
        for m in cls.SSN_PATTERN.finditer(text):
            detected_types.add("SSN")
            count += 1
            details.append({"type": "SSN", "span": [m.start(), m.end()]})

        # Credit Cards
        for m in cls.CREDIT_CARD_PATTERN.finditer(text):
            raw = m.group(0)
            if cls.luhn_check(raw):
                detected_types.add("CREDIT_CARD")
                count += 1
                details.append({"type": "CREDIT_CARD", "span": [m.start(), m.end()]})

        # Emails
        for m in cls.EMAIL_PATTERN.finditer(text):
            detected_types.add("EMAIL")
            count += 1
            details.append({"type": "EMAIL", "span": [m.start(), m.end()]})

        # Phone numbers
        for m in cls.PHONE_PATTERN.finditer(text):
            detected_types.add("PHONE")
            count += 1
            details.append({"type": "PHONE", "span": [m.start(), m.end()]})

        return PiiDetectionResult(
            has_pii=bool(detected_types),
            detected_types=sorted(list(detected_types)),
            redacted_count=count,
            details=details,
        )

    @classmethod
    def mask_text(cls, text: str) -> str:
        """Redacts detected PII tokens in text with placeholder labels."""
        if not text:
            return ""

        text = cls.SSN_PATTERN.sub("[REDACTED_SSN]", text)

        for m in cls.CREDIT_CARD_PATTERN.finditer(text):
            raw = m.group(0)
            if cls.luhn_check(raw):
                text = text.replace(raw, "[REDACTED_CREDIT_CARD]")

        text = cls.EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
        text = cls.PHONE_PATTERN.sub("[REDACTED_PHONE]", text)

        return text

