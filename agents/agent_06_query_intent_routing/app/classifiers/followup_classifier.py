"""Module 7: Greeting, Conversational, and Follow-Up Query Classifier."""
import re
from typing import List, Optional

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.config.settings import DEFAULT_DOMAIN_TAXONOMY
from agents.agent_06_query_intent_routing.app.schemas.classification import ConversationSignal
from agents.agent_06_query_intent_routing.app.schemas.request import ConversationTurn
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


_PRONOUN_REF_RE = re.compile(r"\b(it|that|this|those|them|they|there|same|he|she|his|her|him)\b", re.IGNORECASE)


def _infer_prior_domain(history: List[ConversationTurn]) -> Optional[str]:
    for turn in reversed(history):
        if turn.domain and turn.domain in DEFAULT_DOMAIN_TAXONOMY:
            return turn.domain
        text_low = turn.content.lower()
        for dom, spec in DEFAULT_DOMAIN_TAXONOMY.items():
            if any(kw in text_low for kw in spec.get("keywords", [])):
                return dom
    return None


def _last_user_query(history: List[ConversationTurn]) -> Optional[str]:
    for turn in reversed(history):
        if turn.role.lower() == "user":
            return turn.content.strip()
    return None


class FollowUpClassifier:
    """Identifies greetings, thank-yous, chitchat, and context-dependent follow-ups."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.llm = llm_client or StructuredLLMClient()

    def classify(
        self,
        query: str,
        history: List[ConversationTurn],
    ) -> ConversationSignal:
        conv_cat = RuleClassifier.match_conversational(query)
        if conv_cat == "GREETING":
            return ConversationSignal(
                is_greeting=True,
                is_conversational_only=True,
                is_follow_up=False,
                category="GREETING",
                confidence=0.98,
            )
        if conv_cat in {"THANK_YOU", "GOODBYE", "CHITCHAT"}:
            return ConversationSignal(
                is_greeting=False,
                is_conversational_only=True,
                is_follow_up=False,
                category=conv_cat,
                confidence=0.95,
            )

        is_rule_followup = RuleClassifier.is_follow_up_phrase(query)
        has_pronoun_with_history = bool(history and _PRONOUN_REF_RE.search(query) and len(query.split()) <= 12)
        prior_domain = _infer_prior_domain(history)
        prev_user_q = _last_user_query(history)

        if is_rule_followup or has_pronoun_with_history:
            reconstructed = self._reconstruct_query(query, prev_user_q, history)
            # "Explain that in simple words" may be conversational simplification or retrieval-light,
            # while "What about sick leave?" keeps retrieval requirement.
            explain_only = bool(re.search(r"\b(explain\s+that|in\s+simple\s+words|simplify)\b", query, re.IGNORECASE))
            return ConversationSignal(
                is_greeting=False,
                is_conversational_only=explain_only and bool(history),
                is_follow_up=True,
                category="FOLLOW_UP",
                reconstructed_query=reconstructed,
                inherited_domain=prior_domain,
                inherited_intent="FOLLOW_UP",
                confidence=0.90 if history else 0.78,
            )

        # Optional LLM fallback for subtle follow-ups when history exists
        if history and self.llm.is_available:
            has_any_ref = bool(_PRONOUN_REF_RE.search(query))
            hist_preview = "\n".join(f"{t.role}: {t.content[:240]}" for t in history[-4:])
            llm_out = self.llm.generate_json(
                system_instruction=(
                    "Classify if the user query is a conversational greeting/chitchat or a follow-up. "
                    "A standalone question with its own subject/entity (e.g. 'What is Alice's GPA?' or 'Where is X located?') "
                    "is NONE, NOT FOLLOW_UP, even if prior turns exist. "
                    "Return JSON with keys: category (NONE|GREETING|THANK_YOU|GOODBYE|CHITCHAT|FOLLOW_UP), "
                    "is_conversational_only (bool), is_follow_up (bool), reconstructed_query (str or null), confidence (0-1)."
                ),
                prompt=f"History:\n{hist_preview}\n\nCurrent query: {query}",
                max_output_tokens=200,
            )
            if llm_out and isinstance(llm_out.get("category"), str):
                cat = llm_out["category"].upper()
                # Do not misclassify standalone entity/factual questions lacking any pronoun/reference as FOLLOW_UP
                if cat == "FOLLOW_UP" and not has_any_ref and len(query.split()) >= 4:
                    cat = "NONE"
                if cat in {"GREETING", "THANK_YOU", "GOODBYE", "CHITCHAT", "FOLLOW_UP"}:
                    return ConversationSignal(
                        is_greeting=(cat == "GREETING"),
                        is_conversational_only=bool(llm_out.get("is_conversational_only", cat != "FOLLOW_UP")),
                        is_follow_up=(cat == "FOLLOW_UP"),
                        category=cat,
                        reconstructed_query=llm_out.get("reconstructed_query"),
                        inherited_domain=prior_domain,
                        confidence=min(1.0, max(0.0, float(llm_out.get("confidence", 0.8)))),
                    )

        return ConversationSignal(
            is_greeting=False,
            is_conversational_only=False,
            is_follow_up=False,
            category="NONE",
            reconstructed_query=None,
            inherited_domain=prior_domain,
            confidence=0.90,
        )

    def _reconstruct_query(
        self,
        query: str,
        prev_user_q: Optional[str],
        history: List[ConversationTurn],
    ) -> str:
        if not prev_user_q:
            return query
        if self.llm.is_available:
            hist_preview = "\n".join(f"{t.role}: {t.content[:240]}" for t in history[-4:])
            llm_out = self.llm.generate_json(
                system_instruction="Rewrite the follow-up into a standalone search query preserving context. Return JSON: {\"reconstructed_query\": \"...\"}.",
                prompt=f"Conversation:\n{hist_preview}\nFollow-up: {query}",
                max_output_tokens=160,
            )
            if llm_out and isinstance(llm_out.get("reconstructed_query"), str) and llm_out["reconstructed_query"].strip():
                return llm_out["reconstructed_query"].strip()
        return f"{prev_user_q} — Follow-up: {query}"
