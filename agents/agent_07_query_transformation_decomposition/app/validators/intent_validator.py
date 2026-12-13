"""Module 11.1: Intent Preservation Validator."""
import re
from typing import List, Tuple

from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    QueryIntentLabel,
    TransformationMethod,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    IntentAnalysisResult,
)


class IntentValidator:
    """Checks whether a transformed query retains the user's primary intent."""

    @staticmethod
    def validate(
        *,
        transformed_text: str,
        method: TransformationMethod,
        original_intent: IntentAnalysisResult,
    ) -> Tuple[bool, List[str]]:
        if method in {
            TransformationMethod.ORIGINAL,
            TransformationMethod.DECOMPOSED,
            TransformationMethod.MULTI_HOP,
            TransformationMethod.EXPANDED,
        }:
            return True, []

        t_low = transformed_text.lower()
        reasons: List[str] = []

        if original_intent.primary_intent == QueryIntentLabel.COMPARATIVE:
            # Rewritten comparative query should keep comparative or multi-subject framing
            has_comp = bool(re.search(r"\b(compare|comparison|versus|vs\.?|difference|differences|between|and|both)\b", t_low))
            if not has_comp:
                reasons.append("Comparative intent signal missing from rewritten query.")

        if original_intent.primary_intent == QueryIntentLabel.NUMERICAL and method == TransformationMethod.REWRITTEN:
            has_num_q = bool(re.search(r"\b(how\s+many|how\s+much|maximum|minimum|limit|number|count|total|days|amount|\d+)\b", t_low))
            if not has_num_q:
                reasons.append("Numerical intent framing missing from rewritten query.")

        return len(reasons) == 0, reasons
