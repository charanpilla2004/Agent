"""Module 11.4: Semantic Drift Validator combining Lexical Overlap & Character N-gram Cosine."""
import math
import re
from typing import Dict, List, Tuple

from agents.agent_07_query_transformation_decomposition.app.core.config import settings


def text_similarity(text_a: str, text_b: str) -> float:
    """Hybrid token + char-3gram cosine similarity avoiding standalone embedding blind spots."""
    def _vec(s: str) -> Dict[str, float]:
        counts: Dict[str, float] = {}
        words = re.findall(r"[a-z0-9]{2,}", s.lower())
        for w in words:
            counts[w] = counts.get(w, 0.0) + 1.5
            for i in range(max(0, len(w) - 2)):
                tri = f"~{w[i:i+3]}"
                counts[tri] = counts.get(tri, 0.0) + 0.5
        return counts

    va, vb = _vec(text_a), _vec(text_b)
    if not va or not vb:
        return 0.0
    dot = sum(v * vb.get(k, 0.0) for k, v in va.items())
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    return round(dot / (na * nb), 4) if na > 0 and nb > 0 else 0.0


class SemanticValidator:
    """Checks for semantic drift between base query and transformed variant."""

    @staticmethod
    def validate(
        *,
        base_query: str,
        transformed_text: str,
        is_atomic_subquery: bool = False,
    ) -> Tuple[bool, float, List[str]]:
        sim = text_similarity(base_query, transformed_text)
        min_thresh = 0.18 if is_atomic_subquery else settings.MIN_SEMANTIC_SIMILARITY
        if sim < min_thresh:
            return False, sim, [f"Semantic similarity ({sim}) below threshold ({min_thresh})."]
        return True, sim, []
