"""Chunking strategy router directing document elements to specialized chunkers."""
from typing import Optional
from agents.agent_03_intelligent_chunking.app.core.code_chunker import CodeAwareChunker
from agents.agent_03_intelligent_chunking.app.core.content_classifier import ContentTypeClassifier
from agents.agent_03_intelligent_chunking.app.core.recursive_chunker import RecursiveChunker
from agents.agent_03_intelligent_chunking.app.core.semantic_chunker import SemanticChunker
from agents.agent_03_intelligent_chunking.app.core.sentence_chunker import SentenceChunker
from agents.agent_03_intelligent_chunking.app.core.structure_chunker import StructureAwareChunker
from agents.agent_03_intelligent_chunking.app.core.table_chunker import TableAwareChunker
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import ChunkingStrategy
from agents.agent_03_intelligent_chunking.app.schemas.routing_schema import (
    ContentType,
    RoutingDecision,
)


class ChunkingStrategyRouter:
    """Evaluates content characteristics and routes to the optimal chunking engine."""

    def __init__(
        self,
        default_chunk_size: int = 800,
        default_overlap: int = 100,
        enable_semantic_chunking: bool = False,
    ):
        self.default_chunk_size = default_chunk_size
        self.default_overlap = default_overlap
        self.enable_semantic = enable_semantic_chunking

        self.recursive_chunker = RecursiveChunker(chunk_size=default_chunk_size, chunk_overlap=default_overlap)
        self.structure_chunker = StructureAwareChunker(max_chunk_size=default_chunk_size, chunk_overlap=default_overlap)
        self.sentence_chunker = SentenceChunker(max_chars=default_chunk_size)
        self.semantic_chunker = SemanticChunker(max_chunk_chars=default_chunk_size)
        self.table_chunker = TableAwareChunker(max_chars_per_chunk=default_chunk_size)
        self.code_chunker = CodeAwareChunker(max_chars_per_chunk=default_chunk_size)

    def route_and_chunk(
        self,
        text: str,
        content_type_hint: Optional[ContentType] = None,
        section_path: Optional[str] = None,
        caption: Optional[str] = None
    ) -> tuple[list[str], RoutingDecision]:
        """Classifies content, selects strategy, executes chunking, and returns chunks with decision metadata."""
        c_type = content_type_hint or ContentTypeClassifier.classify_block(text)

        if c_type == ContentType.TABLE:
            decision = RoutingDecision(
                content_type=c_type,
                selected_strategy=ChunkingStrategy.TABLE_AWARE,
                confidence=0.98,
                reason="Tabular structure detected. Row grouping with repeated header enforced.",
                suggested_chunk_size=self.default_chunk_size,
                suggested_overlap=0
            )
            chunks = self.table_chunker.chunk_table(text, caption=caption)
            return chunks, decision

        if c_type == ContentType.CODE:
            decision = RoutingDecision(
                content_type=c_type,
                selected_strategy=ChunkingStrategy.CODE_AWARE,
                confidence=0.95,
                reason="Programming language syntax detected. AST and block boundaries preserved.",
                suggested_chunk_size=self.default_chunk_size,
                suggested_overlap=0
            )
            chunks = self.code_chunker.chunk_code(text)
            return chunks, decision

        if self.enable_semantic and len(text) > 1200:
            decision = RoutingDecision(
                content_type=c_type,
                selected_strategy=ChunkingStrategy.SEMANTIC,
                confidence=0.88,
                reason="Long-form narrative prose. Topic boundaries determined via cosine similarity.",
                suggested_chunk_size=self.default_chunk_size,
                suggested_overlap=self.default_overlap
            )
            chunks = self.semantic_chunker.chunk_semantically(text)
            return chunks, decision

        # Default standard: Recursive character chunking
        decision = RoutingDecision(
            content_type=c_type,
            selected_strategy=ChunkingStrategy.RECURSIVE,
            confidence=0.92,
            reason="Standard natural language prose. Hierarchical boundary splitting applied.",
            suggested_chunk_size=self.default_chunk_size,
            suggested_overlap=self.default_overlap
        )
        chunks = self.recursive_chunker.split_text(text)
        return chunks, decision

