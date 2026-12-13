"""Module 6.2: Semantic & Signal-Based Complexity Analyzer with conflict detection."""
import re
from typing import List, Optional

from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    QueryComplexityLevel,
    QueryIntentLabel,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    ClassificationMetadataInput,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    AmbiguityReport,
    ComplexityAnalysisResult,
    ExtractedEntityItem,
    IntentAnalysisResult,
)


_MULTI_HOP_CHAIN_RE = re.compile(
    r"\b(identify\s+.*\s+and\s+determine\s+whether|find\s+who\s+.*\s+and\s+(?:check|verify|determine)|"
    r"based\s+on\s+that\s+determine|whose\s+manager\s+.*\s+can\s+approve|step\s+by\s+step)\b",
    re.IGNORECASE,
)


class ComplexityAnalyzer:
    """Classifies complexity into simple/compound/complex/multi_hop/ambiguous/context_dependent."""

    @staticmethod
    def analyze(
        *,
        query: str,
        intent_res: IntentAnalysisResult,
        ambiguity_res: AmbiguityReport,
        entities: List[ExtractedEntityItem],
        has_context_dependency: bool,
        classification_metadata: Optional[ClassificationMetadataInput] = None,
    ) -> ComplexityAnalysisResult:
        signals: List[str] = []
        q_low = query.lower()

        is_multi_hop = bool(_MULTI_HOP_CHAIN_RE.search(q_low)) or (
            classification_metadata is not None and classification_metadata.multi_hop_required is True
        )
        has_comparison = QueryIntentLabel.COMPARATIVE in {l.label for l in intent_res.labels}
        has_multi_part = QueryIntentLabel.MULTI_PART in {l.label for l in intent_res.labels}
        has_conditional = QueryIntentLabel.CONDITIONAL in {l.label for l in intent_res.labels}

        # Multi-aspect count (comma/and facets)
        comma_facets = len(re.findall(r",", query)) + (1 if re.search(r"\band\b", q_low) else 0)
        distinct_emp_types = {e.normalized_value for e in entities if e.entity_type == "EMPLOYEE_TYPE"}

        if is_multi_hop:
            signals.append("multi_hop_dependency_chain")
            level = QueryComplexityLevel.MULTI_HOP
            score = 0.88
        elif ambiguity_res.is_ambiguous and ambiguity_res.ambiguity_level == "high" and not has_context_dependency:
            signals.append("high_ambiguity")
            level = QueryComplexityLevel.AMBIGUOUS
            score = 0.55
        elif has_context_dependency:
            signals.append("conversational_context_dependency")
            level = QueryComplexityLevel.CONTEXT_DEPENDENT
            score = 0.62
        elif (has_comparison and (comma_facets >= 1 or len(distinct_emp_types) >= 2)) or (has_multi_part and has_conditional):
            signals.extend(["comparative_or_conditional", f"facets:{comma_facets}"])
            level = QueryComplexityLevel.COMPLEX
            score = 0.82
        elif has_comparison or has_multi_part or comma_facets >= 2 or len(intent_res.labels) >= 2:
            signals.append("multi_facet_compound")
            level = QueryComplexityLevel.COMPOUND
            score = 0.66
        else:
            signals.append("single_requirement")
            level = QueryComplexityLevel.SIMPLE
            score = 0.25

        # Explicit conflict check against upstream metadata
        conflict = False
        conflict_note: Optional[str] = None
        if classification_metadata is not None:
            up_comp = classification_metadata.complexity.lower()
            if up_comp == "simple" and level in {QueryComplexityLevel.COMPLEX, QueryComplexityLevel.MULTI_HOP}:
                conflict = True
                conflict_note = (
                    f"Upstream complexity='simple' conflicted with runtime '{level.value}'; "
                    "promoted to runtime complexity for safe transformation."
                )

        return ComplexityAnalysisResult(
            level=level,
            score=score,
            signals=signals,
            upstream_conflict_detected=conflict,
            conflict_resolution_note=conflict_note,
        )
