"""Production Persistent Conversation Memory Manager orchestrating PostgreSQL, ChromaDB & LangGraph."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import time
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.exceptions import Agent05Error
from agents.agent_05_query_intake_validation.app.repositories.conversation_repository import (
    ConversationRepository,
)
from backend.memory.checkpointer import (
    PostgresConversationCheckpointer,
    build_memory_preparation_graph,
)
from backend.memory.chroma_memory_store import ChromaConversationMemoryStore
from backend.memory.config import memory_settings
from backend.memory.context_builder import (
    AssembledConversationContext,
    ConversationContextBuilder,
)
from backend.memory.query_rewriter import ContextualQueryRewriter, RewriteResult
from backend.memory.summarizer import ConversationSummarizer, SummarizationResult

logger = logging.getLogger("conversation_memory.manager")


@dataclass
class PreparedConversationMemory:
    conversation_id: str
    tenant_id: str
    user_id: str
    original_query: str
    standalone_query: str
    rewrite_result: RewriteResult
    assembled_context: AssembledConversationContext
    checkpoint_id: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PersistedTurnTelemetry:
    conversation_id: str
    user_message_id: str
    assistant_message_id: str
    chroma_query_stored: bool
    embedding_latency_ms: float
    summarization: SummarizationResult
    checkpoint_id: Optional[str] = None


class ConversationMemoryManager:
    """Coordinates multi-turn conversation memory across PostgreSQL, ChromaDB, and LangGraph checkpoints."""

    def __init__(
        self,
        *,
        chroma_store: Optional[ChromaConversationMemoryStore] = None,
        rewriter: Optional[ContextualQueryRewriter] = None,
        context_builder: Optional[ConversationContextBuilder] = None,
        summarizer: Optional[ConversationSummarizer] = None,
        recent_limit: Optional[int] = None,
        memory_top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        allow_cross_conversation: Optional[bool] = None,
    ) -> None:
        self.chroma_store = chroma_store or ChromaConversationMemoryStore()
        self.rewriter = rewriter or ContextualQueryRewriter()
        self.context_builder = context_builder or ConversationContextBuilder()
        self.summarizer = summarizer or ConversationSummarizer(chroma_store=self.chroma_store)
        self.recent_limit = int(recent_limit or memory_settings.RECENT_HISTORY_LIMIT)
        self.memory_top_k = int(memory_top_k or memory_settings.MEMORY_TOP_K)
        self.similarity_threshold = (
            memory_settings.MEMORY_SIMILARITY_THRESHOLD
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        self.allow_cross_conversation = (
            memory_settings.MEMORY_CROSS_CONVERSATION_ENABLED
            if allow_cross_conversation is None
            else bool(allow_cross_conversation)
        )

    def prepare_context(
        self,
        *,
        db: Session,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        query: str,
        request_id: Optional[str] = None,
    ) -> PreparedConversationMemory:
        """Executes Steps 1-6: ownership check -> recent history -> semantic memory -> rewrite -> context."""
        t_start = time.perf_counter()
        repo = ConversationRepository(db)
        checkpointer = PostgresConversationCheckpointer(db)

        conv = repo.get_conversation_for_tenant(conversation_id=conversation_id, tenant_id=tenant_id)
        if not conv or str(conv.user_id) != str(user_id):
            raise Agent05Error(
                code="CONVERSATION_ACCESS_DENIED",
                message="Conversation not found or access denied.",
                http_status=403,
            )

        timings: Dict[str, float] = {}

        def _load_history(state: Dict[str, Any]) -> Dict[str, Any]:
            recent_rows = repo.get_recent_messages(
                tenant_id=tenant_id,
                user_id=user_id,
                conversation_id=conversation_id,
                limit=self.recent_limit,
            )
            latest_sum = repo.get_latest_summary(
                tenant_id=tenant_id,
                user_id=user_id,
                conversation_id=conversation_id,
            )
            return {"recent_rows": recent_rows, "latest_summary": latest_sum}

        def _semantic_retrieve(state: Dict[str, Any]) -> Dict[str, Any]:
            t_mem = time.perf_counter()
            hits = self.chroma_store.search_memories(
                tenant_id=tenant_id,
                user_id=user_id,
                conversation_id=conversation_id,
                query_text=query,
                top_k=self.memory_top_k,
                similarity_threshold=self.similarity_threshold,
                allow_cross_conversation=self.allow_cross_conversation,
            )
            hit_mids = [h.message_id for h in hits if h.memory_type == "user_query" and h.message_id]
            matched_msgs = repo.get_messages_by_ids(
                tenant_id=tenant_id,
                user_id=user_id,
                message_ids=hit_mids,
                conversation_id=None if self.allow_cross_conversation else conversation_id,
            )
            pairs = repo.get_turn_pairs_for_messages(
                tenant_id=tenant_id,
                user_id=user_id,
                seed_messages=matched_msgs,
            )
            timings["memory_retrieval_latency_ms"] = round((time.perf_counter() - t_mem) * 1000, 2)
            return {"memory_hits": hits, "hydrated_pairs": pairs}

        def _rewrite_query(state: Dict[str, Any]) -> Dict[str, Any]:
            recent_dicts = [
                {"role": str(r.role), "content": str(r.content)}
                for r in (state.get("recent_rows") or [])
            ]
            mem_dicts = [
                {
                    "user_query": str(getattr(u, "content", "") or ""),
                    "assistant_response": str(getattr(a, "content", "") or "") if a else "",
                }
                for u, a in (state.get("hydrated_pairs") or [])
            ]
            latest_sum = state.get("latest_summary")
            sum_txt = str(latest_sum.summary) if latest_sum and getattr(latest_sum, "summary", None) else None
            rw = self.rewriter.rewrite(
                query=query,
                recent_messages=recent_dicts,
                semantic_memories=mem_dicts,
                summary_text=sum_txt,
            )
            return {"rewrite_result": rw}

        def _build_ctx(state: Dict[str, Any]) -> Dict[str, Any]:
            rw: RewriteResult = state["rewrite_result"]
            assembled = self.context_builder.build(
                conversation_id=conversation_id,
                tenant_id=tenant_id,
                user_id=user_id,
                original_query=rw.original_query,
                standalone_query=rw.standalone_query,
                recent_rows=state.get("recent_rows") or [],
                memory_hits=state.get("memory_hits") or [],
                hydrated_pairs=state.get("hydrated_pairs") or [],
                latest_summary=state.get("latest_summary"),
            )
            return {"assembled_context": assembled}

        graph = build_memory_preparation_graph(
            load_history_fn=_load_history,
            semantic_retrieve_fn=_semantic_retrieve,
            rewrite_query_fn=_rewrite_query,
            build_context_fn=_build_ctx,
        )
        final_state = graph.invoke(
            {
                "tenant_id": tenant_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "request_id": request_id or "",
                "original_query": query,
            }
        )

        rw_res: RewriteResult = final_state["rewrite_result"]
        assembled: AssembledConversationContext = final_state["assembled_context"]

        ckpt = checkpointer.save_checkpoint(
            thread_id=conversation_id,
            tenant_id=tenant_id,
            user_id=user_id,
            request_id=request_id,
            stage="context_prepared",
            status="in_progress",
            next_nodes=["document_retrieval", "answer_generation", "persist_turn"],
            state_snapshot={
                "request_id": request_id,
                "was_rewritten": rw_res.was_rewritten,
                "rewrite_method": rw_res.method,
                "clarification_needed": rw_res.clarification_needed,
                "recent_message_count": assembled.recent_message_count,
                "semantic_memory_count": assembled.semantic_memory_count,
                "memory_tokens": assembled.total_memory_tokens,
                "retrieved_memory_ids": [m["message_id"] for m in assembled.semantic_memories],
            },
        )

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        metrics = {
            "conversation_id": conversation_id,
            "tenant_id": tenant_id,
            "memory_retrieval_latency_ms": timings.get("memory_retrieval_latency_ms", 0.0),
            "prepare_total_latency_ms": total_ms,
            "recent_messages_retrieved": assembled.recent_message_count,
            "semantic_memories_retrieved": assembled.semantic_memory_count,
            "memory_context_tokens": assembled.total_memory_tokens,
            "was_rewritten": rw_res.was_rewritten,
            "rewrite_method": rw_res.method,
            "has_summary": bool(assembled.conversation_summary),
        }
        logger.info("Prepared conversation memory: %s", metrics)

        return PreparedConversationMemory(
            conversation_id=conversation_id,
            tenant_id=tenant_id,
            user_id=user_id,
            original_query=rw_res.original_query,
            standalone_query=rw_res.standalone_query,
            rewrite_result=rw_res,
            assembled_context=assembled,
            checkpoint_id=ckpt.checkpoint_id,
            metrics=metrics,
        )

    def persist_turn(
        self,
        *,
        db: Session,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        session_id: str,
        user_query: str,
        assistant_response: str,
        request_id: Optional[str] = None,
        citations: Optional[List[Dict[str, Any]]] = None,
        trace: Optional[List[Dict[str, Any]]] = None,
        standalone_query: Optional[str] = None,
        parent_checkpoint_id: Optional[str] = None,
    ) -> PersistedTurnTelemetry:
        """Step 8: Idempotently saves turn in PostgreSQL, embeds user query in ChromaDB & summarizes."""
        repo = ConversationRepository(db)
        checkpointer = PostgresConversationCheckpointer(db)

        user_meta = {"standalone_query": standalone_query} if standalone_query else {}
        user_msg = repo.add_chat_message(
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
            session_id=session_id,
            role="user",
            content=user_query,
            request_id=request_id,
            message_metadata=user_meta,
        )
        asst_msg = repo.add_chat_message(
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
            session_id=session_id,
            role="assistant",
            content=assistant_response,
            request_id=request_id,
            citations=citations or [],
            trace=trace or [],
        )

        # Update default timestamp/generic conversation title cleanly on first substantive question
        conv = repo.get_conversation_for_tenant(conversation_id=conversation_id, tenant_id=tenant_id)
        if conv and str(conv.user_id) == str(user_id):
            title_now = (conv.title or "").strip()
            if not title_now or title_now.startswith("Chat ") or title_now in {"New RAG Conversation", "Company Knowledge Chat"}:
                conv.title = user_query.strip()[:60]
                db.commit()

        # Store ONLY user query embedding (not assistant response) using deterministic ID
        chroma_ok, embed_ms, chroma_err = self.chroma_store.upsert_user_query(
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
            message_id=user_msg.message_id,
            query_text=user_query,
            created_at=user_msg.created_at.isoformat() if user_msg.created_at else None,
        )

        # Trigger summarization once conversation exceeds configurable threshold
        sum_res = self.summarizer.maybe_summarize(
            repo=repo,
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
        )

        ckpt = checkpointer.save_checkpoint(
            thread_id=conversation_id,
            tenant_id=tenant_id,
            user_id=user_id,
            request_id=request_id,
            stage="completed",
            status="completed",
            next_nodes=[],
            parent_checkpoint_id=parent_checkpoint_id,
            state_snapshot={
                "request_id": request_id,
                "user_message_id": user_msg.message_id,
                "assistant_message_id": asst_msg.message_id,
                "chroma_query_stored": chroma_ok,
                "chroma_error": chroma_err,
                "summary_triggered": sum_res.triggered,
                "summary_id": sum_res.summary_id,
            },
        )

        logger.info(
            "Persisted conversation turn: conv=%s tenant=%s chroma_ok=%s embed_ms=%.2f summary_triggered=%s summary_ms=%.2f",
            conversation_id,
            tenant_id,
            chroma_ok,
            embed_ms,
            sum_res.triggered,
            sum_res.latency_ms,
        )

        return PersistedTurnTelemetry(
            conversation_id=conversation_id,
            user_message_id=user_msg.message_id,
            assistant_message_id=asst_msg.message_id,
            chroma_query_stored=chroma_ok,
            embedding_latency_ms=embed_ms,
            summarization=sum_res,
            checkpoint_id=ckpt.checkpoint_id,
        )

    def delete_conversation(
        self,
        *,
        db: Session,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
    ) -> bool:
        """Deletes PostgreSQL conversation/messages/summaries/checkpoints + ChromaDB vectors."""
        repo = ConversationRepository(db)
        deleted_pg = repo.delete_conversation(
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
        )
        if not deleted_pg:
            return False

        self.chroma_store.delete_conversation_memories(
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
        )
        logger.info("Deleted conversation memory artifacts: conv=%s tenant=%s", conversation_id, tenant_id)
        return True


_DEFAULT_MEMORY_MANAGER: Optional[ConversationMemoryManager] = None


def get_memory_manager() -> ConversationMemoryManager:
    """Shared process-wide ConversationMemoryManager (overridable via FastAPI Depends)."""
    global _DEFAULT_MEMORY_MANAGER
    if _DEFAULT_MEMORY_MANAGER is None:
        _DEFAULT_MEMORY_MANAGER = ConversationMemoryManager()
    return _DEFAULT_MEMORY_MANAGER
