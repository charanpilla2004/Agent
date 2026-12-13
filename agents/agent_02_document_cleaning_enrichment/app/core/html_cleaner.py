"""HTML cleaning, tag stripping, entity decoding, and markup removal."""
import html
import re


class HtmlCleaner:
    """Removes HTML markup, scripts, styles, and decodes HTML entities while preserving document structure."""

    SCRIPT_STYLE_PATTERN = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
    HTML_COMMENT_PATTERN = re.compile(r"<!--.*?-->", re.DOTALL)
    BREAK_TAGS = re.compile(r"<(?:br|p|div|tr|li|h[1-6])[^>]*>", re.IGNORECASE)
    CLOSE_TAGS = re.compile(r"</(?:p|div|tr|li|h[1-6])>", re.IGNORECASE)
    ALL_TAGS = re.compile(r"<[^>]+>")
    EXCESSIVE_SPACES = re.compile(r"[ \t]+")

    @classmethod
    def clean_html(cls, text: str) -> str:
        """Strips HTML markup and unescapes entities."""
        if not text:
            return ""

        # 1. Remove script and style elements completely
        text = cls.SCRIPT_STYLE_PATTERN.sub("", text)

        # 2. Remove HTML comments
        text = cls.HTML_COMMENT_PATTERN.sub("", text)

        # 3. Convert structural tags to newlines
        text = cls.BREAK_TAGS.sub("\n", text)
        text = cls.CLOSE_TAGS.sub("\n", text)

        # 4. Strip all remaining tags
        text = cls.ALL_TAGS.sub(" ", text)

        # 5. Decode HTML entities (&amp;, &nbsp;, &gt;, etc.)
        text = html.unescape(text)

        # 6. Normalize whitespace
        lines = [cls.EXCESSIVE_SPACES.sub(" ", line).strip() for line in text.split("\n")]
        text = "\n".join(line for line in lines if line)

        return text.strip()

