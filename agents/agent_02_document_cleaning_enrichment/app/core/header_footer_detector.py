"""Multi-page header, footer, and boilerplate detection and removal."""
import re
from collections import Counter
from typing import Optional


class HeaderFooterDetector:
    """Detects recurring boilerplate headers, footers, and page numbers across document pages."""

    PAGE_NUMBER_PATTERNS = [
        re.compile(r"^\s*page\s+\d+(\s+(?:of|/)\s+\d+)?\s*$", re.IGNORECASE),
        re.compile(r"^\s*\d+\s*(?:/|of)\s*\d+\s*$", re.IGNORECASE),
        re.compile(r"^\s*-\s*\d+\s*-\s*$"),
        re.compile(r"^\s*\[?\s*\d+\s*\]?\s*$"),
        re.compile(r"^\s*page\s*[-:]?\s*\d+\s*$", re.IGNORECASE),
    ]

    CONFIDENTIALITY_PATTERNS = [
        re.compile(r"^\s*(?:strictly\s+)?confidential\s*(?:[-–]\s*internal\s+use\s+only)?\s*$", re.IGNORECASE),
        re.compile(r"^\s*all\s+rights\s+reserved\s*$", re.IGNORECASE),
    ]

    @classmethod
    def detect_and_clean_pages(
        cls,
        pages_text: list[dict[str, str]],
        min_page_threshold: int = 2,
    ) -> tuple[list[str], set[str]]:
        """
        Analyzes multi-page texts to identify repeated headers and footers.
        Args:
            pages_text: List of dicts with 'page_number' and 'text'.
            min_page_threshold: Minimum pages a line must appear on to be considered boilerplate.
        Returns:
            Tuple of (cleaned_pages_text_list, set_of_detected_boilerplate_lines)
        """
        if not pages_text:
            return [], set()

        total_pages = len(pages_text)
        boilerplate_lines: set[str] = set()

        # If multi-page document, analyze line repetition frequencies
        if total_pages >= 2:
            line_counts_by_page: dict[str, set[int]] = {}
            for item in pages_text:
                p_num = item.get("page_number", 1)
                lines = item.get("text", "").splitlines()
                # Inspect top 3 lines (headers) and bottom 3 lines (footers)
                candidate_lines = set()
                if lines:
                    candidate_lines.update(lines[:3])
                    candidate_lines.update(lines[-3:])

                for line in candidate_lines:
                    norm = " ".join(line.strip().lower().split())
                    if len(norm) > 3 and not norm.startswith("|"):  # Skip table rows
                        line_counts_by_page.setdefault(norm, set()).add(p_num)

            # A line is repeated boilerplate if it appears across multiple distinct pages
            for norm_line, seen_pages in line_counts_by_page.items():
                if len(seen_pages) >= max(2, min_page_threshold):
                    boilerplate_lines.add(norm_line)

        cleaned_pages: list[str] = []
        for item in pages_text:
            lines = item.get("text", "").splitlines()
            retained_lines: list[str] = []

            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue

                # 1. Check page number patterns
                if any(p.match(stripped) for p in cls.PAGE_NUMBER_PATTERNS):
                    continue

                # 2. Check standalone boilerplate confidentiality notices
                if any(p.match(stripped) for p in cls.CONFIDENTIALITY_PATTERNS):
                    continue

                # 3. Check frequency-based recurring headers/footers
                norm = " ".join(stripped.lower().split())
                if norm in boilerplate_lines and not stripped.startswith("|"):
                    continue

                retained_lines.append(stripped)

            cleaned_pages.append("\n".join(retained_lines))

        return cleaned_pages, boilerplate_lines
