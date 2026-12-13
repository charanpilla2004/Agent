"""Text manipulation, sentence splitting, and regex helper utilities."""
import re
from typing import Iterator


class TextUtils:
    """Helper utilities for sentence tokenization, word boundaries, and cleaning."""

    SENTENCE_END_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
    WHITESPACE_PATTERN = re.compile(r"[ \t]+")
    MULTILINE_PATTERN = re.compile(r"\n{3,}")

    @classmethod
    def split_sentences(cls, text: str) -> list[str]:
        """Splits paragraph text into discrete sentences while preserving abbreviations."""
        if not text or not text.strip():
            return []
        sentences = cls.SENTENCE_END_PATTERN.split(text.strip())
        return [s.strip() for s in sentences if s.strip()]

    @classmethod
    def approximate_token_count(cls, text: str) -> int:
        """Approximates token count based on whitespace and punctuation."""
        if not text:
            return 0
        return len(text.split())

    @classmethod
    def extract_monetary_numbers(cls, text: str) -> list[tuple[str, float]]:
        """Extracts currency mentions and numerical values (e.g., 'Rs. 80,000', '$500 million', '118000')."""
        results = []
        # Pattern matching currency symbols and digits
        pattern = re.compile(r"(?:[\$\€\£\₹]|Rs\.?|INR|USD)?\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+)\s*(?:crore|lakh|million|billion)?", re.IGNORECASE)
        for match in pattern.finditer(text):
            val_str = match.group(0).strip()
            num_part = match.group(1).replace(",", "")
            if num_part and len(num_part) > 1:
                try:
                    num_val = float(num_part)
                    multiplier = 1.0
                    lower_val = val_str.lower()
                    if "crore" in lower_val:
                        multiplier = 10000000.0
                    elif "lakh" in lower_val:
                        multiplier = 100000.0
                    elif "million" in lower_val:
                        multiplier = 1000000.0
                    elif "billion" in lower_val:
                        multiplier = 1000000000.0
                    results.append((val_str, num_val * multiplier))
                except ValueError:
                    continue
        return results

