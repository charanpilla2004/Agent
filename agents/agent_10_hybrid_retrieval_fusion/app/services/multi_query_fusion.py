"""Multi-Query & RAG-Fusion Orchestration Service honoring Query Weights, Subquestions & HyDE Safety."""
from typing import Dict, List, Tuple

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import FusionRuntimeConfig
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_response import RetrieverContribution
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.query_context import QueryVariantInfo
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import RawRetrievalCandidate
from agents.agent_10_hybrid_retrieval_fusion.app.services.deduplication_service import MergedCandidateEntry
from agents.agent_10_hybrid_retrieval_fusion.app.strategies.fusion_factory import FusionStrategyFactory


class MultiQueryFusionService:
    """Combines independent (query_variant, retriever) ranking lists safely."""

    @staticmethod
    def enrich_variants(
        candidates: List[RawRetrievalCandidate],
        query_variants: List[QueryVariantInfo],
    ) -> Tuple[List[RawRetrievalCandidate], int]:
        by_qid = {v.query_id: v for v in query_variants}
        distinct_lists = {(c.retriever.value, c.query_id) for c in candidates}
        enriched: List[RawRetrievalCandidate] = []
        for c in candidates:
            v = by_qid.get(c.query_id)
            if v is not None:
                upd = {}
                if v.subquestion_id and not c.subquestion_id:
                    upd["subquestion_id"] = v.subquestion_id
                if v.query_type and c.query_type == "original":
                    upd["query_type"] = v.query_type
                if v.weight is not None and c.query_weight == 1.0:
                    upd["query_weight"] = v.weight
                if v.is_hyde:
                    upd["is_hyde"] = True
                enriched.append(c.model_copy(update=upd) if upd else c)
            else:
                enriched.append(c)
        return enriched, max(1, len(distinct_lists))

    @staticmethod
    def fuse(
        registry: Dict[str, MergedCandidateEntry],
        *,
        config: FusionRuntimeConfig,
        exp_norm_scores: Dict[tuple[str, str, str], float],
        total_query_lists: int,
    ) -> Dict[str, Tuple[float, List[RetrieverContribution]]]:
        strategy = FusionStrategyFactory.create(config.algorithm)
        scored: Dict[str, Tuple[float, List[RetrieverContribution]]] = {}
        for ckey, entry in registry.items():
            scored[ckey] = strategy.score_candidate(
                entry,
                config=config,
                exp_norm_scores=exp_norm_scores,
                total_query_lists=total_query_lists,
            )
        return scored
