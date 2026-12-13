"""Duplicate line and paragraph detection and suppression for extracted documents."""
import hashlib
from typing import Optional


class DuplicateDetector:
    """Identifies and filters repeated lines, duplicated paragraphs, and recurring disclaimer blocks."""

    @classmethod
    def deduplicate_consecutive_lines(cls, text: str) -> str:
        """Removes consecutive identical lines (e.g. repeated page footers or stuttered OCR)."""
        if not text:
            return ""

        lines = text.splitlines()
        deduped = []
        last_norm = None

        for line in lines:
            norm = " ".join(line.strip().lower().split())
            if norm and norm == last_norm and len(norm) > 5:
                # Skip duplicate consecutive line
                continue
            deduped.append(line)
            last_norm = norm if norm else last_norm

        return "\n".join(deduped)

    @classmethod
    def detect_repeated_paragraphs(
        cls, paragraphs: list[str], max_occurrences: int = 2
    ) -> tuple[list[str], list[str]]:
        """
        Analyzes a list of paragraphs and filters those appearing more than max_occurrences times.
        Returns:
            Tuple of (retained_paragraphs, list_of_removed_repeated_paragraphs)
        """
        if not paragraphs:
            return [], []

        counts: dict[str, int] = {}
        for p in paragraphs:
            key = hashlib.md5(p.strip().lower().encode("utf-8")).hexdigest()
            counts[key] = counts.get(key, 0) + 1

        retained = []
        removed = []
        seen: dict[str, int] = {}

        for p in paragraphs:
            key = hashlib.md5(p.strip().lower().encode("utf-8")).hexdigest()
            seen_count = seen.get(key, 0)
            if counts[key] > max_occurrences and seen_count >= 1:
                removed.append(p)
            else:
                retained.append(p)
            seen[key] = seen_count + 1

        return retained, removed

