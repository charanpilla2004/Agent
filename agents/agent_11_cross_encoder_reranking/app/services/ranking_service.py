"""Deterministic Cross-Encoder Ranking Service with Fusion-Order Tie-Breaking."""
from dataclasses import dataclass
from typing import List, Optional

from agents.agent_11_cross_encoder_reranking.app.services.candidate_preprocessor import PreparedCandidate


@dataclass
class ScoredCandidate:
    prepared: PreparedCandidate
    raw_score: Optional[float]
    normalized_score: Optional[float]
    score_computed: bool
    truncated: bool
    query_tokens: int
    doc_tokens: int
    reranker_rank: int = 1


class RankingService:
    """Sorts candidates descending by reranker score preserving original fusion ranks for tie-breaking."""

    @staticmethod
    def rank(
        items: List[ScoredCandidate],
        *,
        fallback_to_fusion_order: bool = False,
    ) -> List[ScoredCandidate]:
        if not items:
            return []

        if fallback_to_fusion_order:
            # Preserve exact Agent 10 fusion order when inference failed completely
            ordered = sorted(
                items,
                key=lambda x: (
                    x.prepared.candidate.fusion_rank,
                    -x.prepared.candidate.fusion_score,
                    x.prepared.candidate.chunk_id,
                ),
            )
        else:
            ordered = sorted(
                items,
                key=lambda x: (
                    0 if x.score_computed and x.raw_score is not None else 1,
                    -(x.raw_score if x.raw_score is not None else -1e9),
                    -x.prepared.candidate.fusion_score,
                    x.prepared.candidate.fusion_rank,
                    x.prepared.candidate.chunk_id,
                ),
            )

        for idx, item in enumerate(ordered, start=1):
            item.reranker_rank = idx
        return ordered
