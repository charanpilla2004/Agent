"""NLP preprocessing: Whitespace, Unicode, HTML unescaping, and structure preservation."""
import html
import re
import unicodedata


class TextNormalizer:
    """Preprocesses raw extracted document text while preserving paragraph and table structure."""

    LIGATURES = {
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "ft",
        "ﬆ": "st",
        "—": " - ",
        "–": " - ",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
    }

    BULLET_PATTERN = re.compile(r"^[\s\t]*[•\-\*\u2022\u2023\u25E6\u2043\u2219]\s*", re.MULTILINE)
    WHITESPACE_INLINE = re.compile(r"[ \t]+")
    EXCESSIVE_NEWLINES = re.compile(r"\n{3,}")

    @classmethod
    def normalize(cls, text: str) -> str:
        """Executes full normalization pass on input text."""
        if not text:
            return ""

        # 1. HTML entity unescaping (&amp; -> &, &lt; -> <)
        text = html.unescape(text)

        # 2. Unicode normalization (NFC ensures consistent accented character representation)
        text = unicodedata.normalize("NFC", text)

        # 3. Replace common ligatures and typographic artifacts
        for lig, rep in cls.LIGATURES.items():
            text = text.replace(lig, rep)

        # 4. Standardize bullet characters to uniform "- "
        text = cls.BULLET_PATTERN.sub("- ", text)

        # 5. Normalize inline whitespace (spaces & tabs)
        lines = [cls.WHITESPACE_INLINE.sub(" ", line).strip() for line in text.split("\n")]
        text = "\n".join(lines)

        # 6. Normalize paragraph breaks (max 2 consecutive newlines to preserve paragraph boundaries)
        text = cls.EXCESSIVE_NEWLINES.sub("\n\n", text)

        return text.strip()

