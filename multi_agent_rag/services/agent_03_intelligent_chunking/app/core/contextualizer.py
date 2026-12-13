"""Contextualization processor enriching chunks with structural and domain prefixes."""
from typing import Optional
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import Chunk


class ContextualizationProcessor:
    """Prepends document titles, section paths, and domain metadata to chunk representations."""

    @classmethod
    def contextualize_chunk(
        cls,
        chunk: Chunk,
        document_title: str,
        domain: Optional[str] = None,
        document_type: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Chunk:
        """Injects contextual header prefix without modifying the original raw text content."""
        parts: list[str] = [f"Document: {document_title}"]

        sec_path = chunk.metadata.section_path
        if sec_path and sec_path != "Document":
            parts.append(f"Section: {sec_path}")

        if chunk.metadata.page_number:
            parts.append(f"Page: {chunk.metadata.page_number}")

        if domain:
            parts.append(f"Domain: {domain.upper()}")

        if document_type:
            parts.append(f"Type: {document_type.upper()}")

        prefix_header = f"[{' | '.join(parts)}]\n"
        chunk.contextualized_content = f"{prefix_header}{chunk.content}"

        return chunk

    @classmethod
    def contextualize_all(
        cls,
        chunks: list[Chunk],
        document_title: str,
        domain: Optional[str] = None,
        document_type: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> list[Chunk]:
        """Applies contextualization across all chunks."""
        for c in chunks:
            cls.contextualize_chunk(c, document_title, domain, document_type, tenant_id)
        return chunks

