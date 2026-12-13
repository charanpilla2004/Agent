"""Optional Post-Reranking Diversity & Redundancy Control Selector (Disabled by Default)."""
import re
from typing import Dict, List, Set

from agents.agent_11_cross_encoder_reranking.app.services.ranking_service import ScoredCandidate


def _token_set(text: str) -> Set[str]:
    return set(re.findall(r"\w{3,}", (text or "").lower()))


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


class DiversitySelector:
    """Optional MMR + per-document diversity selector without calling extra embedding models."""

    @staticmethod
    def select(
        items: List[ScoredCandidate],
        *,
        enabled: bool = False,
        max_per_document: int = 3,
        mmr_lambda: float = 0.7,
        top_n: int = 5,
    ) -> List[ScoredCandidate]:
        if not enabled or len(items) <= 1:
            return items

        pool = list(items)
        selected: List[ScoredCandidate] = []
        doc_counts: Dict[str, int] = {}
        token_cache: Dict[str, Set[str]] = {it.prepared.candidate.chunk_id: _token_set(it.prepared.prepared_text) for it in pool}

        # Normalize relative rerank positions safely in [0, 1] for MMR tradeoff
        scores = [float(it.normalized_score if it.normalized_score is not None else it.prepared.candidate.fusion_score) for it in pool]
        s_min, s_max = min(scores), max(scores)
        span = max(1e-9, s_max - s_min)
        rel_map = {
            it.prepared.candidate.chunk_id: (scores[i] - s_min) / span
            for i, it in enumerate(pool)
        }

        remaining = list(pool)
        while remaining and len(selected) < top_n:
            best_idx = -1
            best_mmr = -1e9
            for idx, cand in enumerate(remaining):
                did = cand.prepared.candidate.document_id
                if max_per_document > 0 and doc_counts.get(did, 0) >= max_per_document:
                    continue
                cid = cand.prepared.candidate.chunk_id
                rel = rel_map[cid]
                if not selected:
                    mmr_val = rel
                else:
                    max_sim = max(
                        _jaccard(token_cache[cid], token_cache[s.prepared.candidate.chunk_id])
                        for s in selected
                    )
                    mmr_val = mmr_lambda * rel - (1.0 - mmr_lambda) * max_sim
                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_idx = idx

            if best_idx == -1:
                break
            chosen = remaining.pop(best_idx)
            selected.append(chosen)
            cdoc = chosen.prepared.candidate.document_id
            doc_counts[cdoc] = doc_counts.get(cdoc, 0) + 1

        for idx, item in enumerate(selected, start=1):
            item.reranker_rank = idx
        return selected
