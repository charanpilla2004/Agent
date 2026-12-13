"""Chunk Integrity & Score Finite-Value Validator for Agent 10."""
import math
from typing import List, Tuple

from agents.agent_10_hybrid_retrieval_fusion.app.exceptions.fusion_exceptions import FusionValidationError
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import RawRetrievalCandidate, RetrieverType


class ChunkValidator:
    """Validates chunk identifiers, finite scores, and provenance metadata."""

    @staticmethod
    def validate_batch(
        candidates: List[RawRetrievalCandidate],
        *,
        reject_malformed: bool = True,
    ) -> Tuple[List[RawRetrievalCandidate], List[str]]:
        valid: List[RawRetrievalCandidate] = []
        errors: List[str] = []

        for c in candidates:
            if not c.chunk_id.strip() or not c.document_id.strip() or not c.query_id.strip():
                msg = f"Malformed candidate missing chunk_id/document_id/query_id."
                if not reject_malformed:
                    raise FusionValidationError(msg)
                errors.append(msg)
                continue

            if math.isnan(c.original_score) or math.isinf(c.original_score):
                msg = f"Non-finite score detected on chunk '{c.chunk_id}'."
                if not reject_malformed:
                    raise FusionValidationError(msg)
                errors.append(msg)
                continue

            if c.retriever not in {RetrieverType.DENSE, RetrieverType.SPARSE}:
                msg = f"Unsupported retriever '{c.retriever}' on chunk '{c.chunk_id}'."
                if not reject_malformed:
                    raise FusionValidationError(msg)
                errors.append(msg)
                continue

            if c.original_rank < 1:
                msg = f"Invalid rank {c.original_rank} on chunk '{c.chunk_id}'."
                if not reject_malformed:
                    raise FusionValidationError(msg)
                errors.append(msg)
                continue

            valid.append(c)

        return valid, errors
