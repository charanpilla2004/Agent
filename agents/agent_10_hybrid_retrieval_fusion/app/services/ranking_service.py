"""Deterministic Candidate Ranking, Subquestion Quota Guarantee & Top-N Selection Service."""
from typing import Dict, List, Tuple

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import FusionRuntimeConfig
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_response import (
    HybridFusedCandidate,
    RetrieverContribution,
)
from agents.agent_10_hybrid_retrieval_fusion.app.services.deduplication_service import MergedCandidateEntry


class RankingService:
    """Sorts fused candidates deterministically without cross-retriever magnitude bias & protects subquestions."""

    @staticmethod
    def _sort_key(cand: HybridFusedCandidate) -> tuple:
        d_rank = cand.original_ranks.get("dense")
        s_rank = cand.original_ranks.get("sparse")
        best_rank = min(r for r in (d_rank, s_rank) if r is not None) if (d_rank is not None or s_rank is not None) else 999999
        return (
            -round(cand.fusion_score, 10),
            -len(cand.retrieval_sources),
            best_rank,
            cand.chunk_id,
        )

    @classmethod
    def rank_and_select(
        cls,
        built_candidates: List[HybridFusedCandidate],
        *,
        config: FusionRuntimeConfig,
    ) -> Tuple[List[HybridFusedCandidate], bool]:
        if not built_candidates:
            return [], True

        ordered = sorted(built_candidates, key=cls._sort_key)
        ordered = ordered[: config.max_candidates]
        top_n = config.top_n

        # Guarantee minimum representation per decomposed subquestion_id before global truncation
        selected: List[HybridFusedCandidate] = []
        coverage_ok = True
        if config.subquestion_coverage_enabled and config.min_candidates_per_subquestion > 0:
            subq_ids: List[str] = []
            for c in ordered:
                for sq in c.subquestion_ids:
                    if sq not in subq_ids:
                        subq_ids.append(sq)

            if subq_ids:
                chosen_ids: set[str] = set()
                for sq in subq_ids:
                    sq_cands = [c for c in ordered if sq in c.subquestion_ids and c.chunk_id not in chosen_ids]
                    take = sq_cands[: config.min_candidates_per_subquestion]
                    if len(take) < config.min_candidates_per_subquestion and len([c for c in ordered if sq in c.subquestion_ids]) >= config.min_candidates_per_subquestion:
                        coverage_ok = False
                    for item in take:
                        if len(selected) < top_n:
                            selected.append(item)
                            chosen_ids.add(item.chunk_id)

                # Fill remainder up to top_n with highest overall fused scores
                for c in ordered:
                    if len(selected) >= top_n:
                        break
                    if c.chunk_id not in chosen_ids:
                        selected.append(c)
                        chosen_ids.add(c.chunk_id)

                selected.sort(key=cls._sort_key)
            else:
                selected = ordered[:top_n]
        else:
            selected = ordered[:top_n]

        final_ranked: List[HybridFusedCandidate] = [
            cand.model_copy(update={"final_rank": idx})
            for idx, cand in enumerate(selected, start=1)
        ]
        return final_ranked, coverage_ok
