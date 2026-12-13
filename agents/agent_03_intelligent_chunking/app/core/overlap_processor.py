"""Overlap processor preserving narrative and contextual continuity between adjacent chunks."""
import re
from typing import Optional


class OverlapProcessor:
    """Calculates and applies clean sentence-aware overlaps between sequential chunks."""

    SENTENCE_END_PATTERN = re.compile(r"(?<=[.!?])\s+")

    @classmethod
    def apply_sentence_aware_overlap(
        cls,
        chunks: list[str],
        overlap_chars: int = 100
    ) -> list[str]:
        """Appends overlapping tail context from previous chunk to subsequent chunk."""
        if len(chunks) <= 1 or overlap_chars <= 0:
            return chunks

        overlapped: list[str] = [chunks[0]]

        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            curr = chunks[i]

            # Extract last N characters of previous chunk
            candidate_overlap = prev[-overlap_chars:] if len(prev) > overlap_chars else prev
            
            # Find natural sentence or word break within overlap candidate
            split_points = list(cls.SENTENCE_END_PATTERN.finditer(candidate_overlap))
            if split_points:
                clean_overlap = candidate_overlap[split_points[-1].end():].strip()
            else:
                space_idx = candidate_overlap.find(" ")
                clean_overlap = candidate_overlap[space_idx + 1:].strip() if space_idx >= 0 else candidate_overlap.strip()

            if clean_overlap and not curr.startswith(clean_overlap):
                combined = f"... {clean_overlap} {curr}"
            else:
                combined = curr

            overlapped.append(combined)

        return overlapped

