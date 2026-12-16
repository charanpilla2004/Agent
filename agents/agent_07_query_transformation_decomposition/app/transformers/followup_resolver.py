"""Module 7.6: Follow-Up & Coreference Resolver over Authorized Conversation History."""
import json
import re
from typing import Dict, Optional

from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    ConversationContextInput,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    FollowUpResolutionResult,
)
from agents.agent_07_query_transformation_decomposition.app.services.llm_service import Agent7LLMService


_FOLLOWUP_TRIGGER_RE = re.compile(
    r"(?:^\s*(?:what|how)\s+about\b|\b(it|its|they|them|their|that|this|those|these|previous\s+one|same\s+policy)\b)",
    re.IGNORECASE,
)
_WHAT_ABOUT_SUBJ_RE = re.compile(r"^\s*(?:what|how)\s+about\s+([a-zA-Z0-9\-\s]{2,50}?)\??\s*$", re.IGNORECASE)


class FollowUpResolver:
    """Resolves conversational coreferences strictly within authorized turn history."""

    def __init__(self, llm_service: Optional[Agent7LLMService] = None):
        self.llm = llm_service or Agent7LLMService()

    def resolve(
        self,
        *,
        original_query: str,
        context: ConversationContextInput,
    ) -> FollowUpResolutionResult:
        matches = _FOLLOWUP_TRIGGER_RE.findall(original_query)
        has_what_about = bool(_WHAT_ABOUT_SUBJ_RE.match(original_query))
        was_followup = bool(matches or has_what_about)
        active_topic = context.active_topic

        if not was_followup:
            return FollowUpResolutionResult(
                was_follow_up=False,
                resolved_query=original_query,
                active_topic=active_topic,
            )

        # Collect recent user AND assistant turns for accurate coreference resolution
        recent_user_turns = [
            m.content.strip()
            for m in context.relevant_messages
            if m.role.lower() == "user" and m.content.strip()
        ]
        recent_turns_dicts = [
            {"role": m.role.lower(), "content": m.content.strip()}
            for m in context.relevant_messages
            if m.content.strip()
        ]
        last_user_q = recent_user_turns[-1] if recent_user_turns else None

        # Detect topic shift: if user explicitly introduces a completely new subject not in topic
        if active_topic and last_user_q:
            topic_words = {w.lower() for w in re.findall(r"[a-zA-Z]{4,}", active_topic)}
            q_words = {w.lower() for w in re.findall(r"[a-zA-Z]{4,}", original_query)}
            if len(q_words) >= 5 and topic_words and not (topic_words & q_words) and not _FOLLOWUP_TRIGGER_RE.search(original_query):
                return FollowUpResolutionResult(
                    was_follow_up=False,
                    resolved_query=original_query,
                    active_topic=None,
                    topic_shifted=True,
                )

        if not last_user_q and not active_topic:
            return FollowUpResolutionResult(
                was_follow_up=True,
                resolved_query=original_query,
                clarification_needed=True,
                clarification_question="Your follow-up references earlier context, but no prior conversation history was found. Could you clarify the subject?",
            )

        # Try structured LLM coreference resolution first
        if self.llm.is_available:
            payload = json.dumps(
                {
                    "active_topic": active_topic,
                    "recent_user_questions": recent_user_turns[-3:],
                    "current_query": original_query,
                },
                ensure_ascii=False,
            )
            llm_out = self.llm.invoke_json(
                prompt_file="followup_resolution.txt",
                user_payload=payload,
                max_output_tokens=220,
            )
            if llm_out and isinstance(llm_out.get("resolved_query"), str) and llm_out["resolved_query"].strip():
                return FollowUpResolutionResult(
                    was_follow_up=True,
                    resolved_query=llm_out["resolved_query"].strip(),
                    active_topic=active_topic,
                    clarification_needed=bool(llm_out.get("clarification_needed", False)),
                    clarification_question=llm_out.get("clarification_question"),
                )

        # Deterministic coreference substitution (reusing user + assistant subject phrases)
        from backend.memory.query_rewriter import _extract_subject_phrases

        _, singular_topic, plural_subject = _extract_subject_phrases(recent_turns_dicts, [], active_topic)
        anchor = last_user_q or f"the company's {active_topic}"
        refs: Dict[str, str] = {}
        what_about_m = _WHAT_ABOUT_SUBJ_RE.match(original_query)
        if what_about_m and last_user_q:
            new_subj = what_about_m.group(1).strip()
            refs["target_subject"] = new_subj
            if active_topic and active_topic.lower() not in last_user_q.lower():
                resolved = f"Regarding {new_subj} under {active_topic}: {last_user_q}"
            else:
                resolved = f"{last_user_q.rstrip('?')} — specifically for {new_subj}?"
            return FollowUpResolutionResult(
                was_follow_up=True,
                resolved_query=resolved,
                resolved_references=refs,
                active_topic=active_topic,
            )

        subject_phrase = singular_topic or active_topic or re.sub(r"^\s*(?:what|how)\s+(?:is|are|about)\s+", "", anchor, flags=re.IGNORECASE).strip(" ?.")
        plural_phrase = plural_subject or subject_phrase
        resolved_q = original_query
        for pron in ("they", "them", "their"):
            pat = re.compile(rf"\b{re.escape(pron)}\b", re.IGNORECASE)
            if pat.search(resolved_q):
                replacement = f"{plural_phrase}'s" if pron == "their" else plural_phrase
                refs[pron] = replacement
                resolved_q = pat.sub(replacement, resolved_q, count=1)
        for pron in ("its", "it", "same policy", "previous one", "that", "this"):
            pat = re.compile(rf"\b{re.escape(pron)}\b", re.IGNORECASE)
            if pat.search(resolved_q):
                replacement = f"{subject_phrase}'s" if pron == "its" else subject_phrase
                refs[pron] = replacement
                resolved_q = pat.sub(replacement, resolved_q, count=1)

        if resolved_q == original_query and last_user_q:
            resolved_q = f"{original_query} (Context: {last_user_q})"

        return FollowUpResolutionResult(
            was_follow_up=True,
            resolved_query=resolved_q,
            resolved_references=refs,
            active_topic=active_topic,
        )
