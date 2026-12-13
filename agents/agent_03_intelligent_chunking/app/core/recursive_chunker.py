"""Recursive character and token-aware text chunker with hierarchical separators."""
from typing import Optional
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    LANGCHAIN_SPLITTER_AVAILABLE = True
except ImportError:
    LANGCHAIN_SPLITTER_AVAILABLE = False


class RecursiveChunker:
    """Recursively splits text into size-bounded chunks using natural hierarchical boundaries."""

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        separators: Optional[list[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS

        if LANGCHAIN_SPLITTER_AVAILABLE:
            self._splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=self.separators,
                length_function=len,
                is_separator_regex=False,
            )
        else:
            self._splitter = None

    def split_text(self, text: str) -> list[str]:
        """Splits a single block of text into ordered chunks."""
        if not text or not text.strip():
            return []

        if len(text) <= self.chunk_size:
            return [text.strip()]

        # Use LangChain's optimized implementation when available
        if self._splitter is not None:
            raw_chunks = self._splitter.split_text(text)
            return [c.strip() for c in raw_chunks if c.strip()]

        # Native resilient fallback: pure Python recursive hierarchical splitter
        return self._native_recursive_split(text, self.separators)

    def _native_recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """Pure-Python hierarchical recursive splitting implementation."""
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        if not separators:
            # Hard character slice fallback
            return [text[i:i + self.chunk_size].strip() for i in range(0, len(text), self.chunk_size - self.chunk_overlap)]

        sep = separators[0]
        splits = text.split(sep) if sep else list(text)
        chunks: list[str] = []
        current_chunk = ""

        for part in splits:
            candidate = f"{current_chunk}{sep}{part}" if current_chunk else part
            if len(candidate) <= self.chunk_size:
                current_chunk = candidate
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                if len(part) > self.chunk_size:
                    # Recurse on remaining separators for oversized part
                    sub_chunks = self._native_recursive_split(part, separators[1:])
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = part

        if current_chunk and current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks

