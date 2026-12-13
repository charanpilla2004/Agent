"""Module 11.6: Type-Aware Query Deduplication (Exact, Normalized & Near-Duplicate)."""
from typing import List, Tuple

from agents.agent_07_query_transformation_decomposition.app.core.config import settings
from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    LifecycleStatus,
    TransformationMethod,
)
from agents.agent_07_query_transformation_decomposition.app.monitoring.metrics import (
    AGENT7_DUPLICATES_REMOVED_TOTAL,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    TransformedQueryRecord,
)
from agents.agent_07_query_transformation_decomposition.app.utils.text_normalizer import (
    normalize_for_dedup,
)
from agents.agent_07_query_transformation_decomposition.app.validators.semantic_validator import (
    text_similarity,
)


class QueryDeduplicator:
    """Removes exact and near-duplicate queries without collapsing distinct query types/methods."""

    @staticmethod
    def deduplicate(queries: List[TransformedQueryRecord]) -> Tuple[List[TransformedQueryRecord], int]:
        kept: List[TransformedQueryRecord] = []
        seen_keys: set[tuple[str, str]] = set()
        removed = 0

        for q in queries:
            if q.validation_status == LifecycleStatus.FAILED:
                kept.append(q)
                continue

            norm = normalize_for_dedup(q.query_text)
            if not norm:
                removed += 1
                continue

            # Original is always preserved; allow same text under distinct retrieval types (dense vs sparse)
            is_orig = q.transformation_method == TransformationMethod.ORIGINAL
            dedup_bucket = "atomic" if q.transformation_method in {TransformationMethod.DECOMPOSED, TransformationMethod.MULTI_HOP} else q.query_type.value
            key = (norm, dedup_bucket)

            if not is_orig and key in seen_keys:
                removed += 1
                AGENT7_DUPLICATES_REMOVED_TOTAL.inc()
                continue

            # Near-duplicate check ONLY within the same query_type/bucket (never drops genuinely different atomic questions)
            if not is_orig and q.transformation_method not in {TransformationMethod.DECOMPOSED, TransformationMethod.MULTI_HOP}:
                too_similar = any(
                    k_prev.query_type == q.query_type
                    and text_similarity(k_prev.query_text, q.query_text) >= settings.DEDUP_SEMANTIC_THRESHOLD
                    for k_prev in kept
                )
                if too_similar:
                    removed += 1
                    AGENT7_DUPLICATES_REMOVED_TOTAL.inc()
                    continue

            seen_keys.add(key)
            kept.append(q)

        return kept, removed
