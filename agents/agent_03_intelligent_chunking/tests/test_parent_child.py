"""Tests for ParentChildChunkGenerator."""
import pytest
from agents.agent_03_intelligent_chunking.app.core.parent_child_generator import (
    ParentChildChunkGenerator,
)
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import (
    ChunkType,
    ChunkingStrategy,
)


def test_parent_child_generator_hierarchy():
    generator = ParentChildChunkGenerator(
        parent_chunk_size=400,
        parent_overlap=50,
        child_chunk_size=100,
        child_overlap=20,
    )

    long_text = (
        "Enterprise document processing requires robust chunking strategies. "
        "Each section preserves contextual semantic continuity for retrieval. "
        "Parent chunks provide wide context for answer generation and synthesis. "
        "Child chunks provide tight, high-precision vector matches for dense retrieval. "
    ) * 4

    parents, children, mappings = generator.generate_hierarchy(
        text=long_text,
        document_id="doc_test_123",
        tenant_id="default_tenant",
        page_number=1,
        section_path="Report > Executive Summary",
        strategy=ChunkingStrategy.RECURSIVE,
    )

    assert len(parents) > 0
    assert len(children) > 0
    assert len(children) >= len(parents)

    for p in parents:
        assert p.chunk_type == ChunkType.PARENT
        assert p.parent_chunk_id is None
        assert p.chunk_id.startswith("chk_p_")

    for c in children:
        assert c.chunk_type == ChunkType.CHILD
        assert c.parent_chunk_id is not None
        assert c.chunk_id.startswith("chk_c_")

