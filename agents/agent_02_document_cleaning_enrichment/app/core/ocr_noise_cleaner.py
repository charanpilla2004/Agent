"""Detects and removes OCR noise, broken hyphenations, zero-width characters, and horizontal dividers."""
import re


class OcrNoiseCleaner:
    """Cleans document noise without corrupting financial, numerical, or legal values."""

    ZERO_WIDTH_CHARS = re.compile(r"[\u200B\u200C\u200D\uFEFF\u00A0]")
    HORIZONTAL_DIVIDERS = re.compile(r"^[-=_*~]{3,}\s*$", re.MULTILINE)
    CONTROL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
    HYPHENATED_LINEBREAK = re.compile(r"(\b[a-zA-Z]{2,})-\n\s*([a-zA-Z]{2,}\b)")

    # Targeted OCR repair for structured patterns (never blind replacement)
    INVOICE_OCR_FIX = re.compile(r"\b(INV|PO)[-_ ]?([0-9IlO]{4,})", re.IGNORECASE)

    @classmethod
    def clean_noise(cls, text: str) -> str:
        """Applies selective noise cleaning to text."""
        if not text:
            return ""

        # 1. Remove zero-width spaces and non-breaking spaces
        text = cls.ZERO_WIDTH_CHARS.sub(" ", text)

        # 2. Strip non-printable ASCII control characters
        text = cls.CONTROL_CHARS.sub("", text)

        # 3. Strip horizontal markdown and text divider lines (e.g. -----------)
        text = cls.HORIZONTAL_DIVIDERS.sub("", text)

        # 4. Repair broken word hyphenations across line breaks (e.g., 'tech-\nnologies' -> 'technologies')
        text = cls.HYPHENATED_LINEBREAK.sub(r"\1\2", text)

        # 5. Context-aware OCR correction for invoice codes only (e.g., lNV -> INV)
        text = re.sub(r"\blNV-", "INV-", text)
        text = re.sub(r"\blnvoice\b", "Invoice", text, flags=re.IGNORECASE)
        text = re.sub(r"\bTotaI\b", "Total", text)

        return text.strip()

    @classmethod
    def remove_noise(cls, text: str) -> str:
        """Backward-compatible alias for clean_noise."""
        return cls.clean_noise(text)


# Backwards compatibility alias
NoiseRemover = OcrNoiseCleaner

