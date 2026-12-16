"""Long-conversation rolling summarization storing summaries in PostgreSQL and ChromaDB."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import time
from typing import Any, List, Optional

from agents.agent_05_query_intake_validation.app.repositories.conversation_repository import (
    ConversationRepository,
)
from backend.memory.chroma_memory_store import ChromaConversationMemoryStore
from backend.memory.config import memory_settings

logger = logging.getLogger("conversation_memory.summarizer")


@dataclass
class SummarizationResult:
    triggered: bool = False
    summary_id: Optional[str] = None
    summary_text: Optional[str] = None
    message_start_id: Optional[str] = None
    message_end_id: Optional[str] = None
    latency_ms: float = 0.0
    vector_stored: bool = False


class ConversationSummarizer:
    """Summarizes older turns once history exceeds threshold without deleting original messages."""

    def __init__(
        self,
        *,
        chroma_store: Optional[ChromaConversationMemoryStore] = None,
        trigger_threshold: Optional[int] = None,
        recent_window: Optional[int] = None,
        llm_client: Optional[Any] = None,
        use_llm: bool = True,
    ) -> None:
        self.chroma_store = chroma_store
        self.trigger_threshold = int(
            memory_settings.SUMMARY_TRIGGER_MESSAGES if trigger_threshold is None else trigger_threshold
        )
        self.recent_window = int(
            memory_settings.SUMMARY_RECENT_WINDOW if recent_window is None else recent_window
        )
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
    def _deterministic_summary(
        older_messages: List[Any],
        prior_summary: Optional[str] = None,
    ) -> str:
        topics: List[str] = []
        facts: List[str] = []
        unresolved: List[str] = []

        for m in older_messages:
            role = (getattr(m, "role", "") or "").lower()
            text = re.sub(r"\s+", " ", (getattr(m, "content", "") or "").strip())
            if not text:
                continue
            if role == "user":
                topics.append(text[:160])
            elif role == "assistant":
                if any(kw in text.lower() for kw in ("insufficient", "could you clarify", "not found")):
                    unresolved.append(text[:160])
                else:
                    facts.append(text[:220])

        parts: List[str] = []
        if prior_summary:
            parts.append(f"Earlier Summary: {prior_summary.strip()[:350]}")
        if topics:
            parts.append("Questions/Entities Discussed: " + " | ".join(topics[:6]))
        if facts:
            parts.append("Key Facts & Decisions: " + " | ".join(facts[:6]))
        if unresolved:
            parts.append("Open/Unresolved Items: " + " | ".join(unresolved[:3]))
        return "\n".join(parts)[:1800] or "Conversation history summarized."

    def _generate_summary_text(
        self,
        older_messages: List[Any],
        prior_summary: Optional[str] = None,
    ) -> str:
        llm = self._get_llm()
        if llm is not None:
            transcript = "\n".join(
                f"{(getattr(m, 'role', 'user') or 'user').upper()}: {(getattr(m, 'content', '') or '').strip()[:400]}"
                for m in older_messages
            )
            prompt = (
                (f"Existing Summary:\n{prior_summary}\n\n" if prior_summary else "")
                + f"Older Conversation Messages to Fold into Summary:\n{transcript}"
            )
            sys_inst = (
                "Create a concise, factual conversation summary preserving key entities, numbers, dates, "
                "decisions, user preferences, and unresolved questions. Never invent facts not in the messages."
            )
            try:
                out = llm.generate_content(
                    prompt=prompt,
                    system_instruction=sys_inst,
                    temperature=0.0,
                    max_output_tokens=360,
                )
                if out and out.strip():
                    return out.strip()[:2000]
            except Exception as exc:
                logger.debug("LLM summary fallback to deterministic summarizer: %s", exc)

        return self._deterministic_summary(older_messages, prior_summary=prior_summary)

    def maybe_summarize(
        self,
        *,
        repo: ConversationRepository,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        force: bool = False,
    ) -> SummarizationResult:
        t0 = time.perf_counter()
        total = repo.get_message_count(tenant_id=tenant_id, user_id=user_id, conversation_id=conversation_id)
        if not force and total < self.trigger_threshold:
            return SummarizationResult(triggered=False)

        all_msgs = repo.get_conversation_messages(
            tenant_id=tenant_id, user_id=user_id, conversation_id=conversation_id
        )
        keep_recent = min(self.recent_window, max(2, len(all_msgs) // 2))
        older_slice = all_msgs[:-keep_recent] if len(all_msgs) > keep_recent else []
        if not older_slice:
            return SummarizationResult(triggered=False)

        latest_sum = repo.get_latest_summary(tenant_id=tenant_id, user_id=user_id, conversation_id=conversation_id)
        if latest_sum:
            end_idx = next(
                (i for i, m in enumerate(older_slice) if m.message_id == latest_sum.message_end_id),
                -1,
            )
            unsummarized = older_slice[end_idx + 1 :] if end_idx >= 0 else older_slice
            if not force and len(unsummarized) < 4:
                return SummarizationResult(triggered=False)
            target_msgs = unsummarized or older_slice
        else:
            target_msgs = older_slice

        start_id = str(target_msgs[0].message_id)
        end_id = str(target_msgs[-1].message_id)
        summary_text = self._generate_summary_text(
            target_msgs,
            prior_summary=latest_sum.summary if latest_sum else None,
        )

        rec = repo.save_summary(
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
            summary_text=summary_text,
            message_start_id=start_id,
            message_end_id=end_id,
        )

        vec_ok = False
        if self.chroma_store is not None:
            vec_ok, _, _ = self.chroma_store.upsert_conversation_summary(
                tenant_id=tenant_id,
                user_id=user_id,
                conversation_id=conversation_id,
                summary_id=rec.summary_id,
                message_start_id=start_id,
                message_end_id=end_id,
                summary_text=summary_text,
                updated_at=rec.updated_at.isoformat() if rec.updated_at else None,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return SummarizationResult(
            triggered=True,
            summary_id=rec.summary_id,
            summary_text=summary_text,
            message_start_id=start_id,
            message_end_id=end_id,
            latency_ms=latency_ms,
            vector_stored=vec_ok,
        )
