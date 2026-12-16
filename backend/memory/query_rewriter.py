"""Contextual follow-up query rewriting over authorized conversation history and semantic memories."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger("conversation_memory.rewriter")

_PRONOUN_REF_RE = re.compile(
    r"\b(it|its|they|them|their|theirs|that|this|those|these|same\s+policy|same\s+one|previous\s+one|earlier\s+one)\b",
    re.IGNORECASE,
)
_WHAT_ABOUT_RE = re.compile(
    r"^\s*(?:what|how)\s+about\s+(.+?)\??\s*$",
    re.IGNORECASE,
)
_SHORT_FOLLOWUP_RE = re.compile(
    r"^\s*(?:and\s+|also\s+|then\s+|so\s+)?(?:can\s+i|how\s+many|how\s+much|when|where|who|which|why|what\s+if)\b",
    re.IGNORECASE,
)


@dataclass
class RewriteResult:
    original_query: str
    standalone_query: str
    was_rewritten: bool = False
    clarification_needed: bool = False
    clarification_question: Optional[str] = None
    resolved_references: Dict[str, str] = field(default_factory=dict)
    method: str = "passthrough"


def _extract_subject_phrases(
    recent_messages: List[Dict[str, str]],
    semantic_memories: List[Dict[str, str]],
    summary_text: Optional[str] = None,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Extracts (last_user_query, singular_topic, plural_subject) strictly from prior conversation."""
    last_user_q: Optional[str] = None
    last_assistant_a: Optional[str] = None

    for msg in reversed(recent_messages or []):
        role = (msg.get("role") or "").lower()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "assistant" and last_assistant_a is None:
            last_assistant_a = content
        elif role == "user" and last_user_q is None:
            last_user_q = content
        if last_user_q and last_assistant_a:
            break

    if not last_user_q and semantic_memories:
        last_user_q = (semantic_memories[0].get("user_query") or "").strip() or None
        last_assistant_a = last_assistant_a or (semantic_memories[0].get("assistant_response") or "").strip() or None

    singular_topic: Optional[str] = None
    if last_user_q:
        cleaned = re.sub(
            r"^\s*(?:what|which|where|when|who|how|explain|describe|tell\s+me\s+about|summarize|list)\s+"
            r"(?:is|are|was|were|did|does|do|the|our|my|about|in|detail)?\s*",
            "",
            last_user_q,
            flags=re.IGNORECASE,
        ).strip(" ?.!")
        cleaned = re.sub(r"^(?:our|the|my|a|an)\s+", "", cleaned, flags=re.IGNORECASE).strip(" ?.!")
        if cleaned and len(cleaned) >= 3:
            singular_topic = cleaned

    plural_subject: Optional[str] = None
    if last_assistant_a:
        # e.g., "Employees receive 20 annual leave days." -> "annual leave days"
        m_num_noun = re.search(
            r"\b\d+\s+([a-zA-Z][a-zA-Z0-9\-]*(?:\s+[a-zA-Z][a-zA-Z0-9\-]*){0,3}s)\b",
            last_assistant_a,
        )
        if m_num_noun:
            plural_subject = m_num_noun.group(1).strip()
        else:
            m_plural = re.findall(
                r"\b([a-zA-Z][a-zA-Z\-]{2,}(?:\s+[a-zA-Z][a-zA-Z\-]{2,}){0,2}s)\b",
                last_assistant_a,
            )
            stopwords = {"employees", "days", "receive", "includes", "provides", "requires", "is", "was"}
            for cand in m_plural:
                if cand.lower() not in stopwords:
                    plural_subject = cand.strip()
                    break

    if not singular_topic and summary_text:
        m_sum = re.search(r"(?:regarding|about|policy|topic)[:\s]+([A-Za-z0-9\-\s]{3,50})", summary_text, re.IGNORECASE)
        if m_sum:
            singular_topic = m_sum.group(1).strip(" .;,")

    return last_user_q, singular_topic, plural_subject


class ContextualQueryRewriter:
    """Rewrites follow-up queries into standalone retrieval queries while preserving original intent."""

    def __init__(self, llm_client: Optional[Any] = None, use_llm: bool = True) -> None:
        self._llm_client = llm_client
        self.use_llm = use_llm

    def _get_llm(self) -> Optional[Any]:
        if not self.use_llm:
            return None
        if self._llm_client is not None:
            return self._llm_client
        try:
            from shared.gemini_client import get_gemini_client

            client = get_gemini_client()
            if getattr(client, "is_configured", False):
                return client
        except Exception:
            return None
        return None

    @staticmethod
    def needs_resolution(query: str) -> bool:
        q = (query or "").strip()
        if not q:
            return False
        if _PRONOUN_REF_RE.search(q) or _WHAT_ABOUT_RE.match(q):
            return True
        if len(q.split()) <= 5 and _SHORT_FOLLOWUP_RE.match(q) and not re.search(r"\b(policy|project|company|resume|university)\b", q, re.IGNORECASE):
            return True
        return False

    def rewrite(
        self,
        *,
        query: str,
        recent_messages: Optional[List[Dict[str, str]]] = None,
        semantic_memories: Optional[List[Dict[str, str]]] = None,
        summary_text: Optional[str] = None,
    ) -> RewriteResult:
        orig = (query or "").strip()
        recent = list(recent_messages or [])
        memories = list(semantic_memories or [])

        if not orig or not self.needs_resolution(orig):
            return RewriteResult(
                original_query=orig,
                standalone_query=orig,
                was_rewritten=False,
                method="passthrough",
            )

        last_user_q, singular_topic, plural_subject = _extract_subject_phrases(recent, memories, summary_text)
        if not recent and not memories and not (summary_text or "").strip():
            return RewriteResult(
                original_query=orig,
                standalone_query=orig,
                was_rewritten=False,
                clarification_needed=True,
                clarification_question=(
                    "Your question refers to earlier context, but no prior conversation history was found. "
                    "Could you specify which policy, topic, or document you mean?"
                ),
                method="clarification_no_history",
            )

        # 1. Try LLM contextual rewriting when configured
        llm = self._get_llm()
        if llm is not None:
            hist_lines = []
            if summary_text:
                hist_lines.append(f"Summary: {summary_text.strip()[:500]}")
            for m in recent[-6:]:
                role = (m.get("role") or "user").capitalize()
                content = (m.get("content") or "").strip()[:360]
                if content:
                    hist_lines.append(f"{role}: {content}")
            for mem in memories[:3]:
                uq = (mem.get("user_query") or "").strip()[:200]
                ar = (mem.get("assistant_response") or "").strip()[:240]
                if uq:
                    hist_lines.append(f"Earlier Memory User: {uq}")
                if ar:
                    hist_lines.append(f"Earlier Memory Assistant: {ar}")

            prompt = (
                "Conversation Context:\n"
                + "\n".join(hist_lines)
                + f"\n\nNew Follow-up Query: {orig}\n\n"
                'Return JSON ONLY: {"standalone_query": "...", "was_rewritten": true, '
                '"clarification_needed": false, "clarification_question": null}'
            )
            sys_inst = (
                "You rewrite conversational follow-up questions into standalone search queries. "
                "Resolve pronouns (it, its, they, them, that, this) and ellipses using ONLY the provided conversation context. "
                "Preserve the user's exact intent, never invent facts or numbers not in context, "
                "and set clarification_needed=true only if the reference remains genuinely ambiguous."
            )
            try:
                raw = llm.generate_content(
                    prompt=prompt,
                    system_instruction=sys_inst,
                    temperature=0.0,
                    max_output_tokens=220,
                )
                if raw:
                    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw.strip(), re.IGNORECASE)
                    cleaned_json = fenced.group(1).strip() if fenced else raw.strip()
                    m_obj = re.search(r"\{[\s\S]*\}", cleaned_json)
                    if m_obj:
                        parsed = json.loads(m_obj.group(0))
                        sq = str(parsed.get("standalone_query") or "").strip()
                        clar_needed = bool(parsed.get("clarification_needed", False))
                        clar_q = parsed.get("clarification_question")
                        if sq:
                            return RewriteResult(
                                original_query=orig,
                                standalone_query=sq,
                                was_rewritten=(sq.lower() != orig.lower()),
                                clarification_needed=clar_needed,
                                clarification_question=str(clar_q) if clar_q else None,
                                method="llm",
                            )
            except Exception as exc:
                logger.debug("LLM query rewrite fallback to deterministic resolver: %s", exc)

        # 2. Deterministic pronoun and follow-up resolution
        resolved_refs: Dict[str, str] = {}
        what_about_m = _WHAT_ABOUT_RE.match(orig)
        if what_about_m and last_user_q:
            new_subj = what_about_m.group(1).strip()
            resolved_refs["target_subject"] = new_subj
            rewritten = f"{last_user_q.rstrip('?')} — specifically for {new_subj}?"
            return RewriteResult(
                original_query=orig,
                standalone_query=rewritten,
                was_rewritten=True,
                resolved_references=resolved_refs,
                method="deterministic_what_about",
            )

        rewritten = orig
        plural_target = plural_subject or singular_topic
        singular_target = singular_topic or plural_subject

        if plural_target:
            for pron in ("they", "them", "their", "theirs", "those", "these"):
                pat = re.compile(rf"\b{re.escape(pron)}\b", re.IGNORECASE)
                if pat.search(rewritten):
                    repl = f"{plural_target}'s" if pron in {"their", "theirs"} else plural_target
                    resolved_refs[pron] = repl
                    rewritten = pat.sub(repl, rewritten, count=1)

        if singular_target:
            for pron in ("its", "it", "same policy", "same one", "previous one", "earlier one", "that", "this"):
                pat = re.compile(rf"\b{re.escape(pron)}\b", re.IGNORECASE)
                if pat.search(rewritten):
                    repl = f"{singular_target}'s" if pron == "its" else singular_target
                    resolved_refs[pron] = repl
                    rewritten = pat.sub(repl, rewritten, count=1)

        # Ground rewritten query with policy/topic context when topic keyword is missing
        if singular_topic and singular_topic.lower() not in rewritten.lower():
            rewritten = f"{rewritten.rstrip(' ?.')} under the {singular_topic}?"

        if rewritten == orig and last_user_q:
            rewritten = f"{orig.rstrip(' ?.')} (regarding {singular_topic or last_user_q})?"

        return RewriteResult(
            original_query=orig,
            standalone_query=rewritten,
            was_rewritten=(rewritten.lower() != orig.lower()),
            resolved_references=resolved_refs,
            method="deterministic",
        )
