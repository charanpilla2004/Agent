"""Token-bounded conversation memory context builder avoiding duplication and noise."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.memory.chroma_memory_store import MemorySearchHit
from backend.memory.config import memory_settings


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


@dataclass
class AssembledConversationContext:
    conversation_id: str
    tenant_id: str
    user_id: str
    original_query: str
    standalone_query: str
    recent_messages: List[Dict[str, str]] = field(default_factory=list)
    semantic_memories: List[Dict[str, Any]] = field(default_factory=list)
    conversation_summary: Optional[str] = None
    formatted_memory_block: str = ""
    total_memory_tokens: int = 0
    recent_message_count: int = 0
    semantic_memory_count: int = 0


class ConversationContextBuilder:
    """Assembles summary, recent PostgreSQL turns, and non-duplicate ChromaDB semantic memories."""

    def __init__(self, max_memory_tokens: Optional[int] = None) -> None:
        self.max_memory_tokens = int(max_memory_tokens or memory_settings.MEMORY_CONTEXT_TOKEN_LIMIT)

    def build(
        self,
        *,
        conversation_id: str,
        tenant_id: str,
        user_id: str,
        original_query: str,
        standalone_query: str,
        recent_rows: List[Any],
        memory_hits: List[MemorySearchHit],
        hydrated_pairs: List[tuple[Any, Optional[Any]]],
        latest_summary: Optional[Any] = None,
    ) -> AssembledConversationContext:
        recent_msgs: List[Dict[str, str]] = []
        recent_ids: set[str] = set()
        seen_turn_keys: set[tuple[str, str]] = set()

        for row in recent_rows or []:
            mid = str(getattr(row, "message_id", "") or "")
            role = str(getattr(row, "role", "user") or "user").lower()
            content = str(getattr(row, "content", "") or "").strip()
            if mid:
                recent_ids.add(mid)
            if not content:
                continue
            dedup_key = (role, content.lower())
            if dedup_key in seen_turn_keys:
                continue
            seen_turn_keys.add(dedup_key)
            recent_msgs.append({"role": role, "content": content, "message_id": mid})

        hit_sim_by_mid: Dict[str, float] = {
            h.message_id: float(h.similarity) for h in (memory_hits or []) if h.message_id
        }
        semantic_memories: List[Dict[str, Any]] = []
        seen_mem_ids: set[str] = set()

        for user_row, assistant_row in hydrated_pairs or []:
            mid = str(getattr(user_row, "message_id", "") or "")
            if not mid or mid in recent_ids or mid in seen_mem_ids:
                continue
            seen_mem_ids.add(mid)
            uq = str(getattr(user_row, "content", "") or "").strip()
            ar = str(getattr(assistant_row, "content", "") or "").strip() if assistant_row else ""
            if not uq:
                continue
            semantic_memories.append(
                {
                    "message_id": mid,
                    "conversation_id": str(getattr(user_row, "conversation_id", conversation_id)),
                    "user_query": uq,
                    "assistant_response": ar,
                    "similarity": hit_sim_by_mid.get(mid, 0.0),
                    "memory_type": "user_query",
                }
            )

        # Include summary hits from semantic search when not already matching latest_summary
        latest_sum_text = str(getattr(latest_summary, "summary", "") or "").strip() or None
        for hit in memory_hits or []:
            if hit.memory_type == "conversation_summary" and hit.text.strip():
                if not latest_sum_text or hit.text.strip() != latest_sum_text:
                    semantic_memories.append(
                        {
                            "message_id": hit.message_id,
                            "conversation_id": hit.conversation_id,
                            "user_query": f"[Archived Conversation Summary] {hit.text.strip()}",
                            "assistant_response": "",
                            "similarity": hit.similarity,
                            "memory_type": "conversation_summary",
                        }
                    )

        # Token-budgeted formatted memory text for LLM grounding separation
        sections: List[str] = []
        remaining_tokens = self.max_memory_tokens

        if latest_sum_text:
            block = f"CONVERSATION_SUMMARY:\n{latest_sum_text}"
            tok = estimate_tokens(block)
            if tok <= remaining_tokens:
                sections.append(block)
                remaining_tokens -= tok

        if recent_msgs:
            # Keep newest turns within remaining token budget
            selected_recent: List[str] = []
            used_recent = 0
            for m in reversed(recent_msgs):
                line = f"{m['role'].upper()}: {m['content']}"
                ltok = estimate_tokens(line)
                if selected_recent and used_recent + ltok > max(200, int(remaining_tokens * 0.65)):
                    break
                selected_recent.append(line)
                used_recent += ltok
            selected_recent.reverse()
            if selected_recent:
                sections.append("RECENT_CONVERSATION_HISTORY:\n" + "\n".join(selected_recent))
                remaining_tokens = max(0, remaining_tokens - used_recent)

        if semantic_memories and remaining_tokens > 80:
            mem_lines: List[str] = []
            for mem in semantic_memories:
                line = f"- Prior User Query (sim={mem['similarity']:.2f}): {mem['user_query']}"
                if mem.get("assistant_response"):
                    line += f"\n  Prior Assistant Answer: {mem['assistant_response'][:400]}"
                ltok = estimate_tokens(line)
                if ltok > remaining_tokens:
                    break
                mem_lines.append(line)
                remaining_tokens -= ltok
            if mem_lines:
                sections.append("RELEVANT_HISTORICAL_MEMORIES:\n" + "\n".join(mem_lines))

        formatted_block = "\n\n".join(sections)
        total_tok = estimate_tokens(formatted_block)

        return AssembledConversationContext(
            conversation_id=conversation_id,
            tenant_id=tenant_id,
            user_id=user_id,
            original_query=original_query,
            standalone_query=standalone_query,
            recent_messages=[{"role": m["role"], "content": m["content"]} for m in recent_msgs],
            semantic_memories=semantic_memories,
            conversation_summary=latest_sum_text,
            formatted_memory_block=formatted_block,
            total_memory_tokens=total_tok,
            recent_message_count=len(recent_msgs),
            semantic_memory_count=len(semantic_memories),
        )
