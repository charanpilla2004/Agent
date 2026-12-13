"""Sentence-based text chunker grouping complete grammatical sentences."""
import re
from typing import Optional


class SentenceChunker:
    """Groups complete grammatical sentences without mid-sentence truncation."""

    SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")

    def __init__(
        self,
        max_sentences: int = 5,
        max_chars: int = 800,
        sentence_overlap: int = 1
    ):
        self.max_sentences = max_sentences
        self.max_chars = max_chars
        self.sentence_overlap = sentence_overlap

    def split_sentences(self, text: str) -> list[str]:
        """Extracts complete sentences from text block."""
        if not text:
            return []
        sentences = [s.strip() for s in self.SENTENCE_SPLIT_PATTERN.split(text) if s.strip()]
        return sentences if sentences else [text.strip()]

    def chunk_by_sentences(self, text: str) -> list[str]:
        """Groups sentences into sized chunks with configurable sentence overlap."""
        sentences = self.split_sentences(text)
        if not sentences:
            return []

        chunks: list[str] = []
        i = 0
        total_sents = len(sentences)

        while i < total_sents:
            current_group: list[str] = []
            current_len = 0
            sent_count = 0

            j = i
            while j < total_sents:
                sent = sentences[j]
                sent_len = len(sent)

                # Check if adding sentence exceeds constraints
                if sent_count >= self.max_sentences or (current_group and (current_len + sent_len + 1) > self.max_chars):
                    break

                current_group.append(sent)
                current_len += sent_len + 1
                sent_count += 1
                j += 1

            # Handle case where a single sentence is oversized
            if not current_group and j < total_sents:
                current_group.append(sentences[j])
                j += 1

            if current_group:
                chunks.append(" ".join(current_group).strip())

            # Advance index respecting sentence overlap
            step = max(1, len(current_group) - self.sentence_overlap)
            i += step

        return chunks

