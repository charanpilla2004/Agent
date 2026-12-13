"""Score Preservation & Optional Experimental Normalization Service for Agent 10."""
import math
from typing import Dict, List

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import ScoreNormalizationMode
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import RawRetrievalCandidate


class ScoreHandler:
    """Preserves original scores strictly apart; provides safe optional Min-Max & Z-Score normalization."""

    @staticmethod
    def compute_experimental_normalized_scores(
        candidates: List[RawRetrievalCandidate],
        mode: ScoreNormalizationMode,
    ) -> Dict[tuple[str, str, str], float]:
        """Returns {(retriever, query_id, chunk_key): normalized_score} when experimental normalization enabled.

        Standard RRF / Weighted RRF ignore normalized scores and rely strictly on rank_r(d).
        """
        if mode == ScoreNormalizationMode.NONE or not candidates:
            return {}

        # Group separately by (retriever, query_id) so cosine & BM25 distributions NEVER mix
        by_group: Dict[tuple[str, str], List[RawRetrievalCandidate]] = {}
        for c in candidates:
            if math.isfinite(c.original_score):
                by_group.setdefault((c.retriever.value, c.query_id), []).append(c)

        normalized: Dict[tuple[str, str, str], float] = {}
        for (rname, qid), items in by_group.items():
            scores = [i.original_score for i in items]
            if mode == ScoreNormalizationMode.MIN_MAX:
                s_min = min(scores)
                s_max = max(scores)
                span = s_max - s_min
                for it in items:
                    ckey = f"{it.tenant_id}:{it.document_id}:{it.document_version}:{it.chunk_id}"
                    val = 1.0 if span <= 1e-12 else (it.original_score - s_min) / span
                    normalized[(rname, qid, ckey)] = round(val, 6)
            elif mode == ScoreNormalizationMode.Z_SCORE:
                mean = sum(scores) / len(scores)
                var = sum((s - mean) ** 2 for s in scores) / len(scores)
                std = math.sqrt(var)
                for it in items:
                    ckey = f"{it.tenant_id}:{it.document_id}:{it.document_version}:{it.chunk_id}"
                    val = 0.0 if std <= 1e-12 else (it.original_score - mean) / std
                    normalized[(rname, qid, ckey)] = round(val, 6)

        return normalized
