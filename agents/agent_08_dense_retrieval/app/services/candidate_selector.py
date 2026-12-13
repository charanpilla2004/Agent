"""Top-K Candidate Selection, Grouping & Deduplication Service (no RRF)."""
from typing import Dict, List, Optional

from agents.agent_08_dense_retrieval.app.api.schemas.response_schema import RetrievedCandidate
from agents.agent_08_dense_retrieval.app.utils.deduplication import deduplicate_candidates


class CandidateSelector:
    """Applies stable chunk deduplication, per-document caps, optional minimum score, and Top-K trimming."""

    @staticmethod
    def select(
        candidates: List[RetrievedCandidate],
        *,
        top_k: int,
        minimum_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
    ) -> List[RetrievedCandidate]:
        if not candidates:
            return []

        deduped = deduplicate_candidates(candidates)

        if minimum_score is not None:
            deduped = [c for c in deduped if c.similarity_score >= minimum_score]

        if max_per_document is not None and max_per_document > 0:
            doc_counts: Dict[str, int] = {}
            capped: List[RetrievedCandidate] = []
            for cand in deduped:
                did = cand.source.document_id
                cnt = doc_counts.get(did, 0)
                if cnt < max_per_document:
                    capped.append(cand)
                    doc_counts[did] = cnt + 1
            deduped = capped

        return deduped[: max(1, top_k)]
