"""Text cleaning, ligature unification, and hyphenation repair."""
import re
import unicodedata


class TextProcessor:
    """Cleans and standardizes raw extracted text."""

    LIGATURE_MAP = {
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "ft",
        "ﬆ": "st",
    }

    @classmethod
    def clean_text(cls, text: str) -> str:
        """Applies comprehensive text normalization."""
        if not text:
            return ""

        # 1. Unicode normalization (NFKC)
        normalized = unicodedata.normalize("NFKC", text)

        # 2. Fix ligatures
        for lig, repl in cls.LIGATURE_MAP.items():
            normalized = normalized.replace(lig, repl)

        # 3. Fix hyphenation at line breaks (e.g. "com- \n puter" -> "computer")
        normalized = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", normalized)

        # 4. Collapse irregular whitespace while preserving newlines
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
        cleaned = "\n".join(lines).strip()

        # 5. Remove non-printable / control characters except \n and \t
        cleaned = "".join(ch for ch in cleaned if ch in ("\n", "\t") or not unicodedata.category(ch).startswith("C"))

        return cleaned

