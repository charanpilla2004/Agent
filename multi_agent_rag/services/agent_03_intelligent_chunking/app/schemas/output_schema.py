"""Output contract emitted by Agent 03 Intelligent Chunking & Chunk Management."""
from typing import Any, Optional
from pydantic import BaseModel, Field
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import (
    Chunk,
    ParentChildMapping,
)


class ChunkQualityScorecard(BaseModel):
    """Production quality-control validation scorecard for chunk sets."""
    total_evaluated: int = 0
    empty_chunks_rejected: int = 0
    boundary_integrity_score: float = 1.0  # 0.0 to 1.0
    parent_child_integrity_score: float = 1.0
    duplicate_chunks_pruned: int = 0
    validation_status: str = "PASSED"  # PASSED, WARNING, FAILED
    validation_notes: list[str] = Field(default_factory=list)


class ChunkRegistryManifest(BaseModel):
    """Canonical contract delivered downstream to Agent 04 Embedding & Indexing."""
    document_id: str
    tenant_id: str = "default_tenant"
    status: str = "COMPLETED"
    contract_version: str = "1.0.0"
    total_parent_chunks: int = 0
    total_child_chunks: int = 0
    total_chunks: int = 0
    parent_chunks: list[Chunk] = Field(default_factory=list)
    child_chunks: list[Chunk] = Field(default_factory=list)
    chunks: list[Chunk] = Field(default_factory=list)
    parent_child_map: list[ParentChildMapping] = Field(default_factory=list)
    strategy_distribution: dict[str, int] = Field(default_factory=dict)
    quality: ChunkQualityScorecard = Field(default_factory=ChunkQualityScorecard)
    processing_duration_ms: float = 0.0


class ChunkingHandoffPayload(BaseModel):
    """EventBus payload dispatched to Agent 04 Embedding & Indexing."""
    event_id: str
    event_type: str = "document.chunking.completed"
    source_agent: str = "agent_03_intelligent_chunking"
    target_agent: str = "agent_04_indexing_embedding"
    document_id: str
    tenant_id: str = "default_tenant"
    manifest: ChunkRegistryManifest

