"""Metadata and source tracker maintaining origin provenance, offsets, hashes, and entity grounding."""
import hashlib
from typing import Optional
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import (
    Chunk,
    ChunkMetadata,
    ChunkType,
    ChunkingStrategy,
)


class MetadataSourceTracker:
    """Computes stable deterministic IDs, SHA-256 hashes, offsets, and entity linkages."""

    @classmethod
    def generate_chunk_id(
        cls,
        document_id: str,
        page_number: int,
        chunk_index: int,
        chunk_type: ChunkType = ChunkType.STANDARD
    ) -> str:
        """Generates deterministic, unique chunk identifier."""
        doc_prefix = document_id[:8] if len(document_id) >= 8 else document_id
        type_prefix = "p" if chunk_type == ChunkType.PARENT else ("c" if chunk_type == ChunkType.CHILD else "std")
        return f"chk_{type_prefix}_{doc_prefix}_p{page_number}_{chunk_index}"

    @classmethod
    def compute_hash(cls, content: str) -> str:
        """Generates 16-character SHA-256 content digest."""
        return hashlib.sha256(content.strip().encode("utf-8")).hexdigest()[:16]

    @classmethod
    def enrich_chunk_metadata(
        cls,
        chunk: Chunk,
        available_entities: Optional[list[dict]] = None,
        available_keywords: Optional[list[str]] = None,
    ) -> Chunk:
        """Grounds extracted entities and keywords from Agent 02 that appear in this chunk."""
        text_lower = chunk.content.lower()

        # Link matching entities
        if available_entities:
            matched_entities = []
            for e in available_entities:
                e_text = e.get("text", "")
                if e_text and len(e_text) > 2 and e_text.lower() in text_lower:
                    matched_entities.append(f"{e_text} ({e.get('type', 'MISC')})")
            chunk.metadata.entities_present = matched_entities[:10]

        # Link matching keywords
        if available_keywords:
            matched_keywords = [k for k in available_keywords if k and k.lower() in text_lower]
            chunk.metadata.keywords_present = matched_keywords[:8]

        # Token count calculation
        chunk.metadata.token_count = max(1, len(chunk.content.split()))
        chunk.metadata.char_count = len(chunk.content)
        chunk.metadata.content_hash = cls.compute_hash(chunk.content)

        return chunk

