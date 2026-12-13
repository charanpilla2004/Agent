"""Stage 4 & 9: Dedicated Query Normalization Service.
Preserves original_query intact and produces a clean NFC-normalized normalized_query
without applying document-level cleaning (Agent 2) or chunk contextualization (Agent 3).
"""
from dataclasses import dataclass
import re
import unicodedata

from agents.agent_05_query_intake_validation.app.core.config import settings
from agents.agent_05_query_intake_validation.app.services.malformed_input_detection import (
    MalformedInputDetector,
)

# Horizontal whitespace (spaces, tabs, non-breaking spaces, Unicode space separators excluding \n/\r)
_HORIZONTAL_WS_RE = re.compile(r"[^\S\r\n]+")
_EXCESSIVE_NEWLINES_RE = re.compile(r"\n{3,}")
_ALL_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class NormalizationPolicy:
    """Configurable normalization behavior for user queries."""

    preserve_line_breaks: bool = True
    collapse_whitespace: bool = True
    unicode_form: str = "NFC"

    def to_dict(self) -> dict[str, object]:
        return {
            "preserve_line_breaks": self.preserve_line_breaks,
            "collapse_whitespace": self.collapse_whitespace,
            "unicode_form": self.unicode_form,
        }


class QueryNormalizationService:
    """Deterministic query normalizer preserving meaning, punctuation, and multilingual text."""

    def __init__(self, policy: NormalizationPolicy | None = None):
        self.policy = policy or NormalizationPolicy(
            preserve_line_breaks=settings.PRESERVE_LINE_BREAKS,
            collapse_whitespace=settings.COLLAPSE_WHITESPACE,
        )

    def normalize(self, raw_query: str) -> tuple[str, str]:
        """Normalizes user query safely while preserving original_query verbatim.

        Returns:
            (original_query, normalized_query)
        """
        MalformedInputDetector.validate_text_safety(raw_query, field_name="message")
        original_query = raw_query

        # 1. Standardize line endings (\r\n / \r -> \n)
        text = raw_query.replace("\r\n", "\n").replace("\r", "\n")

        # 2. Unicode NFC normalization (critical for Devanagari, accented Latin, etc.)
        text = unicodedata.normalize("NFC", text)

        # 3. Leading and trailing whitespace removal
        text = text.strip()

        # 4. Safe whitespace normalization preserving meaningful punctuation and multiline intent
        if self.policy.collapse_whitespace:
            if self.policy.preserve_line_breaks:
                lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in text.split("\n")]
                text = "\n".join(lines)
                text = _EXCESSIVE_NEWLINES_RE.sub("\n\n", text).strip()
            else:
                text = _ALL_WS_RE.sub(" ", text).strip()

        return original_query, text
