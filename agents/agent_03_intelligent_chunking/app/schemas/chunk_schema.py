"""Chunk data models and parent-child hierarchy schemas."""
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class ChunkType(str, Enum):
    """Categorization of chunks by granularity and structural role."""
    PARENT = "parent"
    CHILD = "child"
    STANDARD = "standard"
    TABLE = "table"
    CODE = "code"
    SEMANTIC = "semantic"


class ChunkingStrategy(str, Enum):
    """Chunking strategy routed by the Strategy Router."""
    RECURSIVE = "recursive"
    STRUCTURE_AWARE = "structure_aware"
    SENTENCE_BASED = "sentence_based"
    SEMANTIC = "semantic"
    TABLE_AWARE = "table_aware"
    CODE_AWARE = "code_aware"
    TOKEN_FALLBACK = "token_fallback"


class ChunkMetadata(BaseModel):
    """Comprehensive tracking metadata for a single chunk."""
    document_id: str
    tenant_id: str = "default_tenant"
    page_number: int = 1
    start_char: int = 0
    end_char: int = 0
    token_count: int = 0
    char_count: int = 0
    section_path: str = "Document"
    content_hash: str = ""
    strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE
    content_type: str = "prose"
    parent_id: Optional[str] = None
    child_ids: list[str] = Field(default_factory=list)
    entities_present: list[str] = Field(default_factory=list)
    keywords_present: list[str] = Field(default_factory=list)
    custom: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Unit of retrieval and semantic indexing."""
    chunk_id: str
    parent_chunk_id: Optional[str] = None
    chunk_type: ChunkType = ChunkType.STANDARD
    chunk_index: int = 0
    content: str
    contextualized_content: str
    metadata: ChunkMetadata


class ParentChildMapping(BaseModel):
    """Hierarchical link connecting a large parent context to smaller retrieval children."""
    parent_id: str
    parent_content: str
    child_chunk_ids: list[str] = Field(default_factory=list)
    page_number: int = 1
    section_path: str = "Document"
    token_count: int = 0

