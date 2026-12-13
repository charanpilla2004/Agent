"""Calibrated Threshold Filtering Service supporting Multiple Degraded/Empty Policies."""
from typing import List, Optional, Tuple

from agents.agent_11_cross_encoder_reranking.app.config.reranker_config import (
    RerankerModelSpec,
    ThresholdPolicy,
)
from agents.agent_11_cross_encoder_reranking.app.config.settings import settings
from agents.agent_11_cross_encoder_reranking.app.services.ranking_service import (
    RankingService,
    ScoredCandidate,
)


class ThresholdService:
    """Evaluates model-specific calibrated relevance thresholds without silent blanket deletion."""

    @staticmethod
    def resolve_threshold(
        *,
        spec: RerankerModelSpec,
        explicit_raw_threshold: Optional[float],
        explicit_norm_threshold: Optional[float],
        query_type: Optional[str] = None,
    ) -> Tuple[Optional[float], bool]:
        """Returns (threshold_value, use_normalized)."""
        offset = settings.QUERY_TYPE_THRESHOLD_OFFSETS.get((query_type or "").lower(), 0.0)
        if explicit_norm_threshold is not None:
            return max(0.0, min(1.0, explicit_norm_threshold + offset)), True
        if explicit_raw_threshold is not None:
            return explicit_raw_threshold + offset, False
        if spec.default_threshold is not None:
            return spec.default_threshold + offset, False
        return spec.normalized_threshold + offset, True

    @classmethod
    def apply_threshold(
        cls,
        ranked: List[ScoredCandidate],
        *,
        spec: RerankerModelSpec,
        policy: ThresholdPolicy,
        explicit_raw_threshold: Optional[float] = None,
        explicit_norm_threshold: Optional[float] = None,
        query_type: Optional[str] = None,
    ) -> Tuple[List[ScoredCandidate], int, bool, List[str]]:
        """Returns (resulting_items, filtered_count, all_below_threshold, warnings)."""
        if not ranked:
            return [], 0, False, []

        thresh, use_norm = cls.resolve_threshold(
            spec=spec,
            explicit_raw_threshold=explicit_raw_threshold,
            explicit_norm_threshold=explicit_norm_threshold,
            query_type=query_type,
        )
        if thresh is None:
            return ranked, 0, False, []

        passing: List[ScoredCandidate] = []
        for item in ranked:
            if not item.score_computed:
                continue
            val = item.normalized_score if use_norm else item.raw_score
            if val is not None and val >= thresh:
                passing.append(item)

        filtered_count = len(ranked) - len(passing)
        if passing:
            return RankingService.rank(passing), filtered_count, False, []

        # All candidates scored below calibrated threshold
        warnings = [f"All {len(ranked)} candidates scored below threshold ({thresh:.3f})."]
        if policy == ThresholdPolicy.STRICT_FILTER:
            return [], len(ranked), True, warnings
        if policy == ThresholdPolicy.FALLBACK_TO_FUSION:
            warnings.append("Threshold policy FALLBACK_TO_FUSION restored original Agent 10 ranking order.")
            return RankingService.rank(ranked, fallback_to_fusion_order=True), 0, True, warnings
        if policy == ThresholdPolicy.RETURN_LOW_CONFIDENCE:
            warnings.append("Returning low-confidence candidates sorted by reranker score.")
            return ranked, 0, True, warnings
        # PASS_UNFILTERED_WITH_WARNING
        return ranked, 0, True, warnings
