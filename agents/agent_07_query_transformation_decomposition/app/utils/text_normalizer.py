"""Safe text normalization utilities preserving entities, numbers, dates, and constraints."""
import re
import unicodedata


_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_whitespace_preserve_content(text: str) -> str:
    """Applies Unicode NFC and collapses extra spaces without stripping punctuation/numbers."""
    if not text:
        return ""
    nfc = unicodedata.normalize("NFC", text)
    no_ctrl = _CONTROL_CHAR_RE.sub("", nfc)
    return re.sub(r"[ \t\r\n]+", " ", no_ctrl).strip()


def normalize_for_dedup(text: str) -> str:
    """Canonical lowercase comparison key used only for duplicate detection."""
    cleaned = clean_whitespace_preserve_content(text).lower()
    cleaned = re.sub(r"[^\w\s\-]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()
