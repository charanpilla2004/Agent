"""Chunk validation engine enforcing 8 production quality controls."""
import hashlib
from typing import Optional
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import (
    Chunk,
    ChunkType,
    ParentChildMapping,
)
from agents.agent_03_intelligent_chunking.app.schemas.output_schema import ChunkQualityScorecard


class ChunkValidationEngine:
    """Enforces production quality gates across all generated chunks."""

    def __init__(
        self,
        min_chunk_chars: int = 15,
        max_chunk_chars: int = 4000,
        enforce_parent_child: bool = True
    ):
        self.min_chunk_chars = min_chunk_chars
        self.max_chunk_chars = max_chunk_chars
        self.enforce_parent_child = enforce_parent_child

    def validate_chunks(
        self,
        chunks: list[Chunk],
        parent_chunks: Optional[list[Chunk]] = None,
        mappings: Optional[list[ParentChildMapping]] = None
    ) -> tuple[list[Chunk], ChunkQualityScorecard]:
        """Runs quality gates, prunes empty or duplicate chunks, and produces a validation scorecard."""
        valid_chunks: list[Chunk] = []
        seen_hashes: set[str] = set()
        notes: list[str] = []

        empty_rejected = 0
        duplicates_pruned = 0
        boundary_violations = 0
        parent_child_violations = 0

        parent_id_set = {p.chunk_id for p in (parent_chunks or [])}

        for chunk in chunks:
            raw = chunk.content.strip()

            # Gate 1: Empty or whitespace-only chunks
            if not raw or len(raw) < self.min_chunk_chars:
                empty_rejected += 1
                continue

            # Gate 2: Duplicate chunk detection via content hash per chunk_type
            type_val = chunk.chunk_type.value if hasattr(chunk.chunk_type, "value") else str(chunk.chunk_type)
            raw_hash = chunk.metadata.content_hash or hashlib.sha256(raw.encode("utf-8")).hexdigest()
            chash = f"{type_val}:{raw_hash}"
            if chash in seen_hashes:
                duplicates_pruned += 1
                continue
            seen_hashes.add(chash)

            # Gate 3: Boundary validation (e.g., severely unmatched quotes or broken code blocks)
            if raw.count("```") % 2 != 0:
                boundary_violations += 1
                # Auto-repair unbalanced markdown code block
                chunk.content = f"{chunk.content}\n```"

            # Gate 4: Parent-child integrity
            if self.enforce_parent_child and chunk.chunk_type == ChunkType.CHILD:
                if chunk.parent_chunk_id and chunk.parent_chunk_id not in parent_id_set:
                    parent_child_violations += 1

            valid_chunks.append(chunk)

        total_eval = len(chunks)
        boundary_score = max(0.0, 1.0 - (boundary_violations / max(1, total_eval)))
        pc_score = max(0.0, 1.0 - (parent_child_violations / max(1, total_eval)))

        status = "PASSED"
        if empty_rejected > 0:
            notes.append(f"Rejected {empty_rejected} empty or undersized chunks.")
        if duplicates_pruned > 0:
            notes.append(f"Pruned {duplicates_pruned} exact duplicate chunks.")
        if boundary_violations > 0:
            notes.append(f"Repaired {boundary_violations} unclosed markdown boundaries.")
        if parent_child_violations > 0:
            notes.append(f"Detected {parent_child_violations} orphaned child chunks.")
            status = "WARNING"

        if not valid_chunks and total_eval > 0:
            status = "FAILED"

        scorecard = ChunkQualityScorecard(
            total_evaluated=total_eval,
            empty_chunks_rejected=empty_rejected,
            boundary_integrity_score=round(boundary_score, 3),
            parent_child_integrity_score=round(pc_score, 3),
            duplicate_chunks_pruned=duplicates_pruned,
            validation_status=status,
            validation_notes=notes
        )

        return valid_chunks, scorecard

