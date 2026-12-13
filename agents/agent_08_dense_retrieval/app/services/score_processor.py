"""Score Statistics & Confidence Diagnostics for Agent 8 (No RRF/Reranking)."""
from typing import Dict, List, Optional

from agents.agent_08_dense_retrieval.app.api.schemas.response_schema import RetrievedCandidate
from agents.agent_08_dense_retrieval.app.core.config import settings


class ScoreProcessor:
    """Computes distribution diagnostics preserving native vector similarity scores."""

    @staticmethod
    def analyze(candidates: List[RetrievedCandidate]) -> Dict[str, Optional[float] | bool]:
        if not candidates:
            return {
                "min_score": None,
                "max_score": None,
                "mean_score": None,
                "is_low_confidence": False,
            }

        scores = [float(c.similarity_score) for c in candidates]
        min_s = round(min(scores), 6)
        max_s = round(max(scores), 6)
        mean_s = round(sum(scores) / len(scores), 6)
        return {
            "min_score": min_s,
            "max_score": max_s,
            "mean_score": mean_s,
            "is_low_confidence": max_s < settings.LOW_CONFIDENCE_SCORE_THRESHOLD,
        }
