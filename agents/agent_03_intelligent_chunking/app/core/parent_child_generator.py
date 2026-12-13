"""Parent-child chunk generator maintaining high-precision retrieval and broad context."""
import hashlib
from typing import Optional
from agents.agent_03_intelligent_chunking.app.core.recursive_chunker import RecursiveChunker
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import (
    Chunk,
    ChunkMetadata,
    ChunkType,
    ChunkingStrategy,
    ParentChildMapping,
)


class ParentChildChunkGenerator:
    """Creates dual-layer retrieval hierarchies: large parent chunks and granular children."""

    def __init__(
        self,
        parent_chunk_size: int = 1600,
        parent_overlap: int = 200,
        child_chunk_size: int = 400,
        child_overlap: int = 50,
    ):
        self.parent_chunk_size = parent_chunk_size
        self.parent_overlap = parent_overlap
        self.child_chunk_size = child_chunk_size
        self.child_overlap = child_overlap

        self.parent_splitter = RecursiveChunker(chunk_size=parent_chunk_size, chunk_overlap=parent_overlap)
        self.child_splitter = RecursiveChunker(chunk_size=child_chunk_size, chunk_overlap=child_overlap)

    def generate_hierarchy(
        self,
        text: str,
        document_id: str,
        tenant_id: str = "default_tenant",
        page_number: int = 1,
        section_path: str = "Document",
        strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
        content_type: str = "prose",
        start_parent_idx: int = 1,
        start_child_idx: int = 1,
    ) -> tuple[list[Chunk], list[Chunk], list[ParentChildMapping]]:
        """Generates parent chunks and divides each parent into referenced child chunks."""
        if not text or not text.strip():
            return [], [], []

        raw_parents = self.parent_splitter.split_text(text)
        if not raw_parents:
            raw_parents = [text.strip()]

        parent_chunks: list[Chunk] = []
        child_chunks: list[Chunk] = []
        mappings: list[ParentChildMapping] = []

        doc_prefix = document_id[:8] if len(document_id) >= 8 else document_id
        global_child_idx = start_child_idx - 1
        global_parent_idx = start_parent_idx - 1

        for p_idx, p_text in enumerate(raw_parents):
            global_parent_idx += 1
            parent_id = f"chk_p_{doc_prefix}_p{page_number}_{global_parent_idx}"
            p_hash = hashlib.sha256(p_text.encode("utf-8")).hexdigest()[:16]
            p_tokens = max(1, len(p_text.split()))

            # Generate child chunks inside this parent
            raw_children = self.child_splitter.split_text(p_text)
            if not raw_children:
                raw_children = [p_text]

            current_child_ids: list[str] = []

            for c_idx, c_text in enumerate(raw_children):
                global_child_idx += 1
                child_id = f"chk_c_{doc_prefix}_p{page_number}_{global_child_idx}"
                current_child_ids.append(child_id)
                c_hash = hashlib.sha256(c_text.encode("utf-8")).hexdigest()[:16]
                c_tokens = max(1, len(c_text.split()))

                child_chunk = Chunk(
                    chunk_id=child_id,
                    parent_chunk_id=parent_id,
                    chunk_type=ChunkType.CHILD,
                    chunk_index=global_child_idx,
                    content=c_text,
                    contextualized_content=c_text,  # Enriched by contextualizer
                    metadata=ChunkMetadata(
                        document_id=document_id,
                        tenant_id=tenant_id,
                        page_number=page_number,
                        token_count=c_tokens,
                        char_count=len(c_text),
                        section_path=section_path,
                        content_hash=c_hash,
                        strategy=strategy,
                        content_type=content_type,
                        parent_id=parent_id
                    )
                )
                child_chunks.append(child_chunk)

            parent_chunk = Chunk(
                chunk_id=parent_id,
                parent_chunk_id=None,
                chunk_type=ChunkType.PARENT,
                chunk_index=p_idx + 1,
                content=p_text,
                contextualized_content=p_text,
                metadata=ChunkMetadata(
                    document_id=document_id,
                    tenant_id=tenant_id,
                    page_number=page_number,
                    token_count=p_tokens,
                    char_count=len(p_text),
                    section_path=section_path,
                    content_hash=p_hash,
                    strategy=strategy,
                    content_type=content_type,
                    child_ids=current_child_ids
                )
            )
            parent_chunks.append(parent_chunk)

            mappings.append(ParentChildMapping(
                parent_id=parent_id,
                parent_content=p_text,
                child_chunk_ids=current_child_ids,
                page_number=page_number,
                section_path=section_path,
                token_count=p_tokens
            ))

        return parent_chunks, child_chunks, mappings

