"""Removes repetitive headers, footers, page numbers, and formatting artifacts."""
import re
from multi_agent_rag.shared.schemas.manifest import ElementReference


class DocumentCleaner:
    """Detects and strips headers, footers, and recurring page artifacts."""

    PAGE_NUMBER_PATTERNS = [
        re.compile(r"^\s*page\s+\d+(\s+of\s+\d+)?\s*$", re.IGNORECASE),
        re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
        re.compile(r"^\s*-\s*\d+\s*-\s*$"),
        re.compile(r"^\s*\d+\s*$"),
    ]

    @classmethod
    def clean(cls, elements: list[ElementReference]) -> list[ElementReference]:
        """Filters out repetitive header/footer artifacts and clean text in place."""
        if not elements:
            return []

        cleaned_elements: list[ElementReference] = []

        # Find potential repetitive headers and footers (appearing on multiple pages)
        text_counts_by_page: dict[str, set[int]] = {}
        for elem in elements:
            t = elem.text.strip().lower()
            if 3 < len(t) < 60:
                text_counts_by_page.setdefault(t, set()).add(elem.page_number)

        # Repetitive if text occurs on >= 3 pages
        repetitive_texts = {t for t, pages in text_counts_by_page.items() if len(pages) >= 3}

        for elem in elements:
            text = elem.text.strip()

            # Skip standalone page numbers
            if any(p.match(text) for p in cls.PAGE_NUMBER_PATTERNS):
                continue

            # Skip recurring exact headers/footers
            if text.lower() in repetitive_texts:
                continue

            cleaned_elements.append(elem)

        return cleaned_elements

