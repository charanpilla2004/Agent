"""Semantic chunker identifying topic boundaries based on adjacent sentence similarity."""
import math
from typing import Optional
from agents.agent_03_intelligent_chunking.app.core.sentence_chunker import SentenceChunker


class SemanticChunker:
    """Forms coherent chunks by detecting thematic shifts between adjacent sentences."""

    def __init__(
        self,
        similarity_threshold: float = 0.65,
        min_chunk_chars: int = 200,
        max_chunk_chars: int = 1000,
    ):
        self.similarity_threshold = similarity_threshold
        self.min_chunk_chars = min_chunk_chars
        self.max_chunk_chars = max_chunk_chars
        self._sentence_chunker = SentenceChunker(max_chars=max_chunk_chars)

    def chunk_semantically(self, text: str) -> list[str]:
        """Detects topic boundaries and forms semantically coherent chunks."""
        sentences = self._sentence_chunker.split_sentences(text)
        if len(sentences) <= 2:
            return [text.strip()] if text.strip() else []

        # Compute term-vector cosine similarities between adjacent sentences
        embeddings = [self._compute_bow_vector(s) for s in sentences]
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = self._cosine_similarity(embeddings[i], embeddings[i + 1])
            similarities.append(sim)

        # Form groups based on similarity drop and character limits
        chunks: list[str] = []
        current_group: list[str] = [sentences[0]]
        current_chars = len(sentences[0])

        for i, sim in enumerate(similarities):
            next_sent = sentences[i + 1]
            next_len = len(next_sent)

            # Split if similarity drops below threshold (and group meets min size)
            # OR if adding sentence exceeds maximum chunk size
            is_semantic_boundary = sim < self.similarity_threshold and current_chars >= self.min_chunk_chars
            is_oversized = (current_chars + next_len + 1) > self.max_chunk_chars

            if is_semantic_boundary or is_oversized:
                chunks.append(" ".join(current_group).strip())
                current_group = [next_sent]
                current_chars = next_len
            else:
                current_group.append(next_sent)
                current_chars += next_len + 1

        if current_group:
            chunks.append(" ".join(current_group).strip())

        return chunks

    def _compute_bow_vector(self, text: str) -> dict[str, float]:
        """Creates normalized term frequency vector for rapid cosine similarity."""
        words = [w.lower() for w in text.split() if len(w) > 2]
        if not words:
            return {}
        counts: dict[str, float] = {}
        for w in words:
            counts[w] = counts.get(w, 0.0) + 1.0
        # Normalize
        norm = math.sqrt(sum(v * v for v in counts.values()))
        if norm > 0:
            for w in counts:
                counts[w] /= norm
        return counts

    def _cosine_similarity(self, v1: dict[str, float], v2: dict[str, float]) -> float:
        """Calculates dot product cosine similarity between two normalized vectors."""
        if not v1 or not v2:
            return 0.5  # Neutral default for very short sentences
        common_words = set(v1.keys()) & set(v2.keys())
        dot = sum(v1[w] * v2[w] for w in common_words)
        return max(0.0, min(1.0, dot))

