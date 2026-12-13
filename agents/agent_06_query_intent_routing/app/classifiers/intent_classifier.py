"""Module 1: Hybrid Query Intent Classifier (Rule + Context + LLM Semantic + Fallback)."""
import re
from typing import Any, List, Optional

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    ClassificationMethod,
    ConversationSignal,
    IntentClassification,
    IntentType,
)
from agents.agent_06_query_intent_routing.app.schemas.request import ConversationTurn
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


class IntentClassifier:
    """Determines the user's primary intent using deterministic rules, context, and optional LLM."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.llm = llm_client or StructuredLLMClient(enabled=settings.USE_LLM_CLASSIFICATION)

    def classify(
        self,
        query: str,
        conversation_signal: ConversationSignal,
        history: Optional[List[ConversationTurn]] = None,
    ) -> IntentClassification:
        rule_signals = RuleClassifier.extract_signals(query)

        # 1. Conversational / Greeting short-circuit
        if conversation_signal.is_greeting:
            return IntentClassification(
                intent=IntentType.GREETING,
                confidence=conversation_signal.confidence or 0.98,
                method=ClassificationMethod.RULE_BASED,
                reason="Greeting phrase matched.",
                signals=["greeting_rule"],
            )
        if conversation_signal.is_conversational_only and not conversation_signal.is_follow_up:
            return IntentClassification(
                intent=IntentType.CONVERSATION,
                confidence=conversation_signal.confidence or 0.95,
                method=ClassificationMethod.RULE_BASED,
                reason=f"Conversational category '{conversation_signal.category}'.",
                signals=[conversation_signal.category.lower()],
            )

        # 2. Rule-based primary hypothesis
        rule_intent, rule_conf, secondary, reason, signal_tags = self._classify_by_rules(
            query, rule_signals, conversation_signal
        )

        # 3. Hybrid LLM semantic refinement when available & query is non-trivial/ambiguous
        if self.llm.is_available and (rule_conf < 0.90 or rule_intent == IntentType.UNKNOWN):
            llm_result = self._classify_with_llm(query, history or [])
            if llm_result is not None:
                llm_intent, llm_conf, llm_reason = llm_result
                if rule_intent == llm_intent:
                    merged_conf = round(min(0.99, max(rule_conf, llm_conf) + 0.04), 3)
                    return IntentClassification(
                        intent=rule_intent,
                        secondary_intents=secondary,
                        confidence=merged_conf,
                        method=ClassificationMethod.HYBRID,
                        reason=f"Rule + LLM consensus: {llm_reason or reason}",
                        signals=signal_tags + ["llm_consensus"],
                    )
                if llm_conf >= 0.78 and rule_conf < 0.85:
                    if rule_intent not in {IntentType.UNKNOWN, llm_intent} and rule_intent not in secondary:
                        secondary.append(rule_intent)
                    return IntentClassification(
                        intent=llm_intent,
                        secondary_intents=secondary,
                        confidence=round(llm_conf, 3),
                        method=ClassificationMethod.HYBRID,
                        reason=f"LLM semantic refinement: {llm_reason}",
                        signals=signal_tags + ["llm_semantic"],
                    )

        if rule_intent == IntentType.UNKNOWN:
            return IntentClassification(
                intent=IntentType.UNKNOWN,
                confidence=0.45,
                method=ClassificationMethod.FALLBACK,
                reason="No clear rule or semantic intent indicators found.",
                signals=signal_tags,
            )

        return IntentClassification(
            intent=rule_intent,
            secondary_intents=secondary,
            confidence=round(rule_conf, 3),
            method=ClassificationMethod.CONVERSATION_CONTEXT if conversation_signal.is_follow_up else ClassificationMethod.RULE_BASED,
            reason=reason,
            signals=signal_tags,
        )

    @staticmethod
    def _classify_by_rules(
        query: str,
        signals: dict[str, Any],
        conv_signal: ConversationSignal,
    ) -> tuple[IntentType, float, List[IntentType], str, List[str]]:
        secondary: List[IntentType] = []
        tags: List[str] = []

        if signals["has_comparison"]:
            tags.append("comparison_pattern")
            if signals["has_summarization"]:
                secondary.append(IntentType.SUMMARIZATION)
            return IntentType.COMPARISON, 0.94, secondary, "Detected explicit comparison terms.", tags

        if signals["has_report_gen"]:
            tags.append("report_generation")
            return IntentType.REPORT_GENERATION, 0.90, secondary, "Detected report generation request.", tags

        if signals["has_api_signal"]:
            tags.append("action_api_request")
            return IntentType.ACTION_REQUEST, 0.88, secondary, "Detected action or external API trigger.", tags

        if signals["has_sql_signal"] or (signals["has_aggregation"] and not signals["has_doc_signal"]):
            # Hybrid SQL + Document queries retain the document/summary primary intent and attach SQL secondary
            if signals["has_doc_signal"] and signals["has_summarization"]:
                secondary.append(IntentType.STRUCTURED_DATA_QUERY)
                tags.extend(["hybrid_doc_sql", "summarization_pattern"])
                return IntentType.SUMMARIZATION, 0.90, secondary, "Hybrid summarization + structured metric query.", tags
            if signals["has_doc_signal"]:
                secondary.append(IntentType.STRUCTURED_DATA_QUERY)
                tags.extend(["hybrid_doc_sql", "information_retrieval"])
                return IntentType.INFORMATION_RETRIEVAL, 0.90, secondary, "Hybrid policy/document + structured metric query.", tags

            if re.search(r"\b(calculate|average|avg|sum|total\s+(?:revenue|sales|expenses)|top\s+\d+|highest|lowest|group\s+by)\b", query, re.IGNORECASE) and not re.search(r"\b(how\s+many|count\s+total|currently\s+active)\b", query, re.IGNORECASE):
                intent = IntentType.AGGREGATION
            else:
                intent = IntentType.STRUCTURED_DATA_QUERY
            tags.append("structured_data_pattern")
            return intent, 0.91, secondary, "Detected structured database/aggregation query indicators.", tags

        if signals["has_summarization"]:
            tags.append("summarization_pattern")
            return IntentType.SUMMARIZATION, 0.92, secondary, "Detected summarization request.", tags

        if conv_signal.is_follow_up:
            tags.append("follow_up_pattern")
            if signals["has_doc_signal"] or conv_signal.inherited_domain:
                secondary.append(IntentType.INFORMATION_RETRIEVAL)
            return IntentType.FOLLOW_UP, 0.89, secondary, "Detected context-dependent follow-up query.", tags

        # General information retrieval detection (wh-words/verbs, domain/doc terms, substantive length)
        q_low = query.lower().strip()
        words = q_low.split()
        starts_wh_or_verb = q_low.startswith(
            ("what", "how", "why", "when", "where", "who", "which", "explain", "describe", "tell", "list", "show", "find", "give")
        )
        is_substantive_question = starts_wh_or_verb or ("?" in q_low and len(words) >= 3)
        if signals["has_doc_signal"] or is_substantive_question:
            conf = 0.92 if (signals["has_doc_signal"] and (signals["has_tenant_possessive"] or is_substantive_question)) else 0.86
            tags.append("information_retrieval")
            return IntentType.INFORMATION_RETRIEVAL, conf, secondary, "Detected factual/policy information retrieval intent.", tags

        if len(words) >= 3:
            tags.append("multi_term_query")
            return IntentType.INFORMATION_RETRIEVAL, 0.72, secondary, "Multi-term query defaulted to information retrieval.", tags

        return IntentType.UNKNOWN, 0.45, secondary, "Short or ambiguous input with unclear intent.", tags

    def _classify_with_llm(self, query: str, history: List[ConversationTurn]) -> Optional[tuple[IntentType, float, str]]:
        allowed = [e.value for e in IntentType]
        hist_str = "\n".join(f"{h.role}: {h.content[:180]}" for h in history[-3:])
        out = self.llm.generate_json(
            system_instruction=(
                f"Classify the user query into one intent from {allowed}. "
                "Return JSON: {\"intent\": \"...\", \"confidence\": 0.0-1.0, \"reason\": \"...\"}."
            ),
            prompt=f"History:\n{hist_str}\nQuery: {query}",
            max_output_tokens=160,
        )
        if not out:
            return None
        try:
            intent = IntentType(str(out.get("intent", "UNKNOWN")).upper())
            conf = min(1.0, max(0.0, float(out.get("confidence", 0.75))))
            return intent, conf, str(out.get("reason", ""))
        except Exception:
            return None
