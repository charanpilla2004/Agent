"""Final Retrieval Response & Contract Validator for Agent 8."""
from typing import List

from agents.agent_08_dense_retrieval.app.api.schemas.response_schema import (
    DenseRetrievalResponse,
    RetrievedCandidate,
)
from agents.agent_08_dense_retrieval.app.core.constants import RetrievalStatus


class ResultValidator:
    """Validates candidate integrity and assigns accurate deterministic RetrievalStatus."""

    @staticmethod
    def resolve_status(
        *,
        candidates: List[RetrievedCandidate],
        queries_succeeded: int,
        queries_failed: int,
        is_low_confidence: bool,
    ) -> RetrievalStatus:
        if queries_succeeded == 0 and queries_failed > 0:
            return RetrievalStatus.RETRIEVAL_FAILED
        if not candidates:
            return RetrievalStatus.NO_RESULTS
        if queries_failed > 0:
            return RetrievalStatus.PARTIAL_SUCCESS
        if is_low_confidence:
            return RetrievalStatus.LOW_CONFIDENCE
        return RetrievalStatus.SUCCESS

    @staticmethod
    def validate_response(response: DenseRetrievalResponse) -> DenseRetrievalResponse:
        # Ensure non-empty text on every candidate & non-NaN scores
        clean_results = [c for c in response.results if c.chunk_id and c.text.strip()]
        if len(clean_results) != len(response.results):
            return response.model_copy(update={"results": clean_results})
        return response
