"""PostgreSQL/SQLite-backed LangGraph Checkpoint Persistence & Memory StateGraph."""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any, Callable, Dict, List, Optional, TypedDict
import uuid
from sqlalchemy import and_, delete, select
from sqlalchemy.orm import Session

from database.models import LangGraphCheckpointModel

logger = logging.getLogger("conversation_memory.checkpointer")

try:
    from langgraph.graph import END as _LG_END, StateGraph as _LGStateGraph  # type: ignore
    HAS_NATIVE_LANGGRAPH = True
except Exception:
    _LG_END = "__end__"
    _LGStateGraph = None
    HAS_NATIVE_LANGGRAPH = False


class _FallbackMemoryStateGraph:
    """API-compatible StateGraph runner when langgraph package is absent in runtime."""

    END = _LG_END

    def __init__(self, _state_schema: Any) -> None:
        self._nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
        self._edges: Dict[str, str] = {}
        self._entry: Optional[str] = None

    def add_node(self, name: str, fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        self._nodes[name] = fn

    def set_entry_point(self, name: str) -> None:
        self._entry = name

    def add_edge(self, src: str, dst: str) -> None:
        self._edges[src] = dst

    def compile(self) -> "_FallbackCompiledGraph":
        return _FallbackCompiledGraph(self._nodes, self._edges, self._entry)


class _FallbackCompiledGraph:
    def __init__(
        self,
        nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]],
        edges: Dict[str, str],
        entry: Optional[str],
    ) -> None:
        self._nodes = nodes
        self._edges = edges
        self._entry = entry

    def invoke(self, initial_state: Dict[str, Any]) -> Dict[str, Any]:
        state = dict(initial_state)
        current = self._entry
        steps = 0
        while current and current != _LG_END:
            steps += 1
            if steps > 32:
                raise RuntimeError("Exceeded maximum graph steps.")
            fn = self._nodes[current]
            patch = fn(state)
            if isinstance(patch, dict):
                state.update(patch)
            current = self._edges.get(current, _LG_END)
        return state


class PostgresConversationCheckpointer:
    """Persists compact LangGraph execution checkpoints keyed by thread_id=conversation_id."""

    def __init__(self, session: Any) -> None:
        if hasattr(session, "_sync"):
            self.session: Session = session._sync
        elif hasattr(session, "sync_session"):
            self.session: Session = session.sync_session
        else:
            self.session: Session = session

    def save_checkpoint(
        self,
        *,
        thread_id: str,
        tenant_id: str,
        user_id: str,
        request_id: Optional[str],
        stage: str,
        status: str = "active",
        next_nodes: Optional[List[str]] = None,
        state_snapshot: Optional[Dict[str, Any]] = None,
        parent_checkpoint_id: Optional[str] = None,
    ) -> LangGraphCheckpointModel:
        now = datetime.now(timezone.utc)
        if parent_checkpoint_id is None:
            latest = self.get_latest_checkpoint(thread_id=thread_id, tenant_id=tenant_id, user_id=user_id)
            parent_checkpoint_id = latest.checkpoint_id if latest else None

        ckpt = LangGraphCheckpointModel(
            checkpoint_id=f"CKPT-{uuid.uuid4().hex[:16].upper()}",
            thread_id=str(thread_id),
            parent_checkpoint_id=parent_checkpoint_id,
            tenant_id=str(tenant_id),
            user_id=str(user_id),
            request_id=request_id,
            stage=stage,
            status=status,
            next_nodes=list(next_nodes or []),
            state_snapshot=dict(state_snapshot or {}),
            created_at=now,
            updated_at=now,
        )
        self.session.add(ckpt)
        self.session.commit()
        self.session.refresh(ckpt)
        return ckpt

    def get_latest_checkpoint(
        self,
        *,
        thread_id: str,
        tenant_id: str,
        user_id: str,
    ) -> Optional[LangGraphCheckpointModel]:
        stmt = (
            select(LangGraphCheckpointModel)
            .where(
                and_(
                    LangGraphCheckpointModel.thread_id == str(thread_id),
                    LangGraphCheckpointModel.tenant_id == str(tenant_id),
                    LangGraphCheckpointModel.user_id == str(user_id),
                )
            )
            .order_by(LangGraphCheckpointModel.created_at.desc(), LangGraphCheckpointModel.checkpoint_id.desc())
            .limit(1)
        )
        return self.session.scalars(stmt).first()

    def list_checkpoints(
        self,
        *,
        thread_id: str,
        tenant_id: str,
        user_id: str,
        limit: int = 20,
    ) -> List[LangGraphCheckpointModel]:
        stmt = (
            select(LangGraphCheckpointModel)
            .where(
                and_(
                    LangGraphCheckpointModel.thread_id == str(thread_id),
                    LangGraphCheckpointModel.tenant_id == str(tenant_id),
                    LangGraphCheckpointModel.user_id == str(user_id),
                )
            )
            .order_by(LangGraphCheckpointModel.created_at.asc())
            .limit(int(limit))
        )
        return list(self.session.scalars(stmt).all())

    def delete_thread_checkpoints(
        self,
        *,
        thread_id: str,
        tenant_id: str,
        user_id: str,
    ) -> int:
        res = self.session.execute(
            delete(LangGraphCheckpointModel).where(
                and_(
                    LangGraphCheckpointModel.thread_id == str(thread_id),
                    LangGraphCheckpointModel.tenant_id == str(tenant_id),
                    LangGraphCheckpointModel.user_id == str(user_id),
                )
            )
        )
        self.session.commit()
        return int(getattr(res, "rowcount", 0) or 0)


class MemoryWorkflowState(TypedDict, total=False):
    tenant_id: str
    user_id: str
    conversation_id: str
    request_id: str
    original_query: str
    recent_rows: List[Any]
    latest_summary: Any
    memory_hits: List[Any]
    hydrated_pairs: List[Any]
    rewrite_result: Any
    assembled_context: Any
    checkpoint_id: str


def build_memory_preparation_graph(
    *,
    load_history_fn: Callable[[MemoryWorkflowState], Dict[str, Any]],
    semantic_retrieve_fn: Callable[[MemoryWorkflowState], Dict[str, Any]],
    rewrite_query_fn: Callable[[MemoryWorkflowState], Dict[str, Any]],
    build_context_fn: Callable[[MemoryWorkflowState], Dict[str, Any]],
) -> Any:
    """Builds the LangGraph / StateGraph pipeline for multi-turn memory preparation."""
    builder = _LGStateGraph(MemoryWorkflowState) if HAS_NATIVE_LANGGRAPH else _FallbackMemoryStateGraph(MemoryWorkflowState)
    builder.add_node("load_recent_history", load_history_fn)
    builder.add_node("retrieve_semantic_memory", semantic_retrieve_fn)
    builder.add_node("rewrite_followup", rewrite_query_fn)
    builder.add_node("build_context", build_context_fn)
    builder.set_entry_point("load_recent_history")
    builder.add_edge("load_recent_history", "retrieve_semantic_memory")
    builder.add_edge("retrieve_semantic_memory", "rewrite_followup")
    builder.add_edge("rewrite_followup", "build_context")
    builder.add_edge("build_context", _LG_END)
    return builder.compile()
