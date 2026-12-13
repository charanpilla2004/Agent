"""Step 2: Embedding Input Preparation.
Prepares clean, normalized, and contextualized text representations for embedding models.
Preserves original raw text strictly untouched.
"""
import hashlib
import re
import unicodedata
from typing import Any, Optional


class InputPreparationError(ValueError):
    """Raised when chunk text fails minimum validity requirements."""
    pass


class EmbeddingInputBuilder:
    """Preprocesses chunk text into standardized embedding model inputs."""

    MIN_TEXT_LENGTH = 5

    @staticmethod
    def normalize_unicode(text: str) -> str:
        """Standardizes equivalent Unicode representations using NFC."""
        if not text:
            return ""
        return unicodedata.normalize("NFC", text)

    @staticmethod
    def strip_control_characters(text: str) -> str:
        """Removes non-printable ASCII control characters except newline and tab."""
        if not text:
            return ""
        return re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", text)

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Collapses consecutive horizontal spaces and excessive newlines."""
        if not text:
            return ""
        # Collapse multiple horizontal spaces and tabs into a single space
        cleaned = re.sub(r"[ \t]+", " ", text)
        # Collapse 3 or more consecutive newlines into double newlines
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    @classmethod
    def clean_text(cls, text: str) -> str:
        """Executes full normalization pipeline on text."""
        norm = cls.normalize_unicode(text)
        stripped = cls.strip_control_characters(norm)
        return cls.normalize_whitespace(stripped)

    @classmethod
    def build_contextual_text(
        cls,
        raw_text: str,
        document_title: Optional[str] = None,
        section: Optional[str] = None,
    ) -> str:
        """Constructs contextual prefix (Document + Section) prepended to chunk text."""
        clean_chunk = cls.clean_text(raw_text)
        
        # Check if already prefixed
        if clean_chunk.startswith("Document:") and "Section:" in clean_chunk[:200]:
            return clean_chunk

        prefix_parts = []
        if document_title and document_title.strip():
            prefix_parts.append(f"Document: {document_title.strip()}")
        if section and section.strip():
            prefix_parts.append(f"Section: {section.strip()}")

        if prefix_parts:
            header = "\n".join(prefix_parts)
            return f"{header}\n\n{clean_chunk}"
        return clean_chunk

    @staticmethod
    def compute_content_hash(text: str) -> str:
        """Generates deterministic 16-character SHA-256 fingerprint."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def prepare_chunk_record(cls, chunk_dict: dict[str, Any]) -> dict[str, Any]:
        """Prepares a single chunk dictionary for the embedding stage.
        
        Guarantees that 'text' retains the original content,
        while 'embedding_text' holds the normalized, contextualized input.
        """
        raw_text = str(chunk_dict.get("text") or chunk_dict.get("content") or "").strip()
        if len(raw_text) < cls.MIN_TEXT_LENGTH:
            raise InputPreparationError(
                f"Chunk text too short for embedding: {len(raw_text)} chars (minimum {cls.MIN_TEXT_LENGTH})"
            )

        doc_title = chunk_dict.get("document_title") or chunk_dict.get("title")
        section = chunk_dict.get("section") or chunk_dict.get("section_path")

        # Use existing embedding_text if provided, otherwise construct from raw_text
        candidate_embedding_text = chunk_dict.get("embedding_text") or chunk_dict.get("contextualized_content")
        if candidate_embedding_text and len(str(candidate_embedding_text).strip()) >= cls.MIN_TEXT_LENGTH:
            final_embedding_text = cls.clean_text(str(candidate_embedding_text))
        else:
            final_embedding_text = cls.build_contextual_text(
                raw_text=raw_text,
                document_title=str(doc_title) if doc_title else None,
                section=str(section) if section else None,
            )

        content_hash = cls.compute_content_hash(final_embedding_text)

        result = dict(chunk_dict)
        result["text"] = raw_text  # strictly preserved
        result["embedding_text"] = final_embedding_text
        result["content_hash"] = content_hash
        return result
