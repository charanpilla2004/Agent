"""Tests for ChunkValidationEngine."""
import pytest
from agents.agent_03_intelligent_chunking.app.core.validation_engine import (
    ChunkValidationEngine,
)
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import (
    Chunk,
    ChunkMetadata,
    ChunkType,
    ChunkingStrategy,
)


def test_validation_engine_prunes_empty_and_duplicates():
    validator = ChunkValidationEngine(min_chunk_chars=10)

    meta = ChunkMetadata(
        document_id="doc_val_01",
        tenant_id="tenant_1",
        page_number=1,
        section_path="Main",
        strategy=ChunkingStrategy.RECURSIVE,
    )

    c1 = Chunk(chunk_id="c1", chunk_type=ChunkType.STANDARD, chunk_index=1, content="Valid text chunk with sufficient length.", contextualized_content="Valid text chunk.", metadata=meta)
    c2 = Chunk(chunk_id="c2", chunk_type=ChunkType.STANDARD, chunk_index=2, content="   ", contextualized_content="   ", metadata=meta)  # empty
    c3 = Chunk(chunk_id="c3", chunk_type=ChunkType.STANDARD, chunk_index=3, content="Valid text chunk with sufficient length.", contextualized_content="Valid text chunk.", metadata=meta)  # duplicate

    valid_chunks, scorecard = validator.validate_chunks([c1, c2, c3])

    assert len(valid_chunks) == 1
    assert scorecard.empty_chunks_rejected == 1
    assert scorecard.duplicate_chunks_pruned == 1
    assert scorecard.validation_status in ("PASSED", "WARNING")

