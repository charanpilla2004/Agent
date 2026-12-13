"""Module 6.1: Multi-Label Query Intent Analyzer (Rule + Structured LLM Output)."""
import re
from typing import List, Optional

from agents.agent_07_query_transformation_decomposition.app.core.constants import QueryIntentLabel
from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    IntentAnalysisResult,
    IntentScore,
)
from agents.agent_07_query_transformation_decomposition.app.services.llm_service import Agent7LLMService


class IntentAnalyzer:
    """Classifies user query across multi-label intents with confidence scores."""

    def __init__(self, llm_service: Optional[Agent7LLMService] = None):
        self.llm = llm_service or Agent7LLMService()

    def analyze(self, query: str, upstream_intent_hint: Optional[str] = None) -> IntentAnalysisResult:
        q_low = query.lower()
        scores: dict[QueryIntentLabel, float] = {}

        if re.search(r"\b(compare|comparison|versus|vs\.?|difference|differences|contrast)\b", q_low):
            scores[QueryIntentLabel.COMPARATIVE] = 0.94
        if re.search(r"\b(how\s+to|steps|step[- ]by[- ]step|procedure|process\s+for|workflow)\b", q_low):
            scores[QueryIntentLabel.PROCEDURAL] = 0.90
        if re.search(r"\b(how\s+many|how\s+much|count|limit|maximum|minimum|total|number\s+of|days|percentage|\d+)\b", q_low):
            scores[QueryIntentLabel.NUMERICAL] = 0.88
        if re.search(r"\b(why|explain|how\s+does|reason|rationale|impact|meaning)\b", q_low):
            scores[QueryIntentLabel.EXPLANATORY] = 0.87
        if re.search(r"\b(if|unless|provided\s+that|when\s+exceeding|eligible\s+if|whether|condition|assuming)\b", q_low):
            scores[QueryIntentLabel.CONDITIONAL] = 0.86
        if re.search(r"\b(analyze|evaluate|determine\s+whether|assess|impact\s+of|relationship\s+between)\b", q_low):
            scores[QueryIntentLabel.ANALYTICAL] = 0.89
        if query.count("?") >= 2 or re.search(r"\b[a-z0-9\- ]+,\s+[a-z0-9\- ]+,?\s+and\s+[a-z0-9\- ]+", q_low) or re.search(r"\band\s+(?:determine|explain|compare|what|how)\b", q_low):
            scores[QueryIntentLabel.MULTI_PART] = 0.89

        # LLM multi-label enrichment when configured
        if self.llm.is_available:
            llm_out = self.llm.invoke_json(
                prompt_file="intent_analysis.txt",
                user_payload=f"Query: {query}\nUpstream hint: {upstream_intent_hint or 'none'}",
                max_output_tokens=260,
            )
            if llm_out and isinstance(llm_out.get("labels"), list):
                for item in llm_out["labels"]:
                    if not isinstance(item, dict):
                        continue
                    try:
                        lbl = QueryIntentLabel(str(item.get("label", "")).upper())
                        conf = min(1.0, max(0.0, float(item.get("confidence", 0.8))))
                        scores[lbl] = max(scores.get(lbl, 0.0), conf)
                    except Exception:
                        continue

        if not scores:
            if upstream_intent_hint and "comp" in upstream_intent_hint.lower():
                scores[QueryIntentLabel.COMPARATIVE] = 0.85
            else:
                scores[QueryIntentLabel.FACTUAL] = 0.88

        ranked: List[IntentScore] = [
            IntentScore(label=k, confidence=round(v, 3))
            for k, v in sorted(scores.items(), key=lambda x: x[1], reverse=True)
        ]
        primary = ranked[0].label
        return IntentAnalysisResult(
            primary_intent=primary,
            labels=ranked,
            overall_confidence=ranked[0].confidence,
            rationale=f"Detected {len(ranked)} intent label(s); primary={primary.value}.",
            method="hybrid" if self.llm.is_available else "rule_semantic",
        )
