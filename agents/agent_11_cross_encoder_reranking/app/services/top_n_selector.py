"""Top-N Selection Service supporting Dynamic/Fixed Limits & Fewer-than-N Cases."""
from typing import List

from agents.agent_11_cross_encoder_reranking.app.services.ranking_service import ScoredCandidate


class TopNSelector:
    """Selects up to top_n candidates deterministically."""

    @staticmethod
    def select(items: List[ScoredCandidate], *, top_n: int) -> List[ScoredCandidate]:
        if not items or top_n < 1:
            return []
        selected = items[:top_n]
        for idx, item in enumerate(selected, start=1):
            item.reranker_rank = idx
        return selected
