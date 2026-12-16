"""ChromaDB semantic conversation memory store reusing existing embedding & client configuration."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from agents.agent_04_indexing_embedding.app.config import settings as agent04_settings
from agents.agent_04_indexing_embedding.app.core.dense_embedder import DenseEmbedder
from agents.agent_04_indexing_embedding.app.core.vector_router import _get_chroma_client
from backend.memory.config import memory_settings

logger = logging.getLogger("conversation_memory.chroma")

_SHARED_EMBEDDERS: Dict[str, DenseEmbedder] = {}


def get_shared_memory_embedder(
    model_name: Optional[str] = None,
    dimension: Optional[int] = None,
) -> DenseEmbedder:
    """Reuses Agent 04 DenseEmbedder instance matching document embedding model & dimension."""
    m_name = model_name or agent04_settings.embedding_model
    dim = int(dimension or agent04_settings.embedding_dimension)
    key = f"{m_name}:{dim}"
    if key not in _SHARED_EMBEDDERS:
        _SHARED_EMBEDDERS[key] = DenseEmbedder(model_name=m_name, dimension=dim)
    return _SHARED_EMBEDDERS[key]


@dataclass
class MemorySearchHit:
    vector_id: str
    tenant_id: str
    user_id: str
    conversation_id: str
    message_id: str
    summary_id: Optional[str]
    memory_type: str
    text: str
    similarity: float
    created_at: str


class ChromaConversationMemoryStore:
    """Persistent ChromaDB vector store for conversational queries and summaries.

    Enforces:
    - Separate `conversation_memory` collection (never mixes with document collection).
    - Existing project embedding model (`agent04_settings.embedding_model`).
    - Mandatory `(tenant_id, user_id)` metadata filtering on every read/delete.
    - Deterministic vector IDs for idempotent upserts across retries.
    """

    def __init__(
        self,
        *,
        chroma_client: Optional[Any] = None,
        chroma_path: Optional[Path] = None,
        collection_name: Optional[str] = None,
        embedder: Optional[DenseEmbedder] = None,
    ) -> None:
        self.chroma_dir = Path(chroma_path or agent04_settings.chroma_storage_path)
        self.collection_name = collection_name or memory_settings.CONVERSATION_MEMORY_COLLECTION
        if self.collection_name == agent04_settings.collection_name:
            raise ValueError("Conversation memory collection must remain separate from document collection.")
        self._chroma_client = chroma_client
        self._embedder = embedder

    @property
    def embedder(self) -> DenseEmbedder:
        if self._embedder is None:
            self._embedder = get_shared_memory_embedder()
        return self._embedder

    def _get_client(self) -> Any:
        if self._chroma_client is not None:
            return self._chroma_client
        self._chroma_client = _get_chroma_client(self.chroma_dir)
        return self._chroma_client

    def _get_collection(self) -> Any:
        client = self._get_client()
        return client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "dimension": int(self.embedder.dimension),
                "embedding_model": self.embedder.model_name,
                "purpose": "conversation_memory",
            },
        )

    @staticmethod
    def build_message_vector_id(tenant_id: str, conversation_id: str, message_id: str) -> str:
        return f"mem_msg:{tenant_id}:{conversation_id}:{message_id}"

    @staticmethod
    def build_summary_vector_id(tenant_id: str, conversation_id: str, summary_id: str) -> str:
        return f"mem_sum:{tenant_id}:{conversation_id}:{summary_id}"

    def _upsert_with_retry(
        self,
        *,
        vector_id: str,
        text: str,
        metadata: Dict[str, Any],
    ) -> tuple[bool, float, Optional[str]]:
        t0 = time.perf_counter()
        if not (text or "").strip():
            return False, 0.0, "empty_text"

        max_attempts = max(1, int(memory_settings.CHROMA_MAX_RETRIES) + 1)
        last_err: Optional[str] = None
        try:
            embedding = self.embedder.embed_text(text.strip(), is_query=False)
        except Exception as exc:
            return False, round((time.perf_counter() - t0) * 1000, 2), f"embed_error:{exc}"

        embed_ms = round((time.perf_counter() - t0) * 1000, 2)
        for attempt in range(max_attempts):
            try:
                col = self._get_collection()
                col.upsert(
                    ids=[vector_id],
                    embeddings=[embedding],
                    documents=[text.strip()],
                    metadatas=[metadata],
                )
                return True, embed_ms, None
            except Exception as exc:
                last_err = str(exc)
                if attempt + 1 < max_attempts:
                    time.sleep(0.05 * (2 ** attempt))
        logger.warning(
            "ChromaDB memory upsert failed safely (non-fatal): tenant=%s conv=%s err=%s",
            metadata.get("tenant_id"),
            metadata.get("conversation_id"),
            last_err,
        )
        return False, embed_ms, last_err

    def upsert_user_query(
        self,
        *,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        message_id: str,
        query_text: str,
        created_at: Optional[str] = None,
    ) -> tuple[bool, float, Optional[str]]:
        """Stores a user query embedding deterministically in `conversation_memory`."""
        ts = created_at or datetime.now(timezone.utc).isoformat()
        vid = self.build_message_vector_id(tenant_id, conversation_id, message_id)
        meta = {
            "tenant_id": str(tenant_id),
            "user_id": str(user_id),
            "conversation_id": str(conversation_id),
            "message_id": str(message_id),
            "memory_type": "user_query",
            "created_at": str(ts),
        }
        return self._upsert_with_retry(vector_id=vid, text=query_text, metadata=meta)

    def upsert_conversation_summary(
        self,
        *,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        summary_id: str,
        message_start_id: str,
        message_end_id: str,
        summary_text: str,
        updated_at: Optional[str] = None,
    ) -> tuple[bool, float, Optional[str]]:
        """Stores a conversation summary embedding deterministically in `conversation_memory`."""
        ts = updated_at or datetime.now(timezone.utc).isoformat()
        vid = self.build_summary_vector_id(tenant_id, conversation_id, summary_id)
        meta = {
            "tenant_id": str(tenant_id),
            "user_id": str(user_id),
            "conversation_id": str(conversation_id),
            "message_id": str(message_end_id),
            "summary_id": str(summary_id),
            "message_start_id": str(message_start_id),
            "message_end_id": str(message_end_id),
            "memory_type": "conversation_summary",
            "created_at": str(ts),
        }
        return self._upsert_with_retry(vector_id=vid, text=summary_text, metadata=meta)

    def search_memories(
        self,
        *,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        query_text: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        allow_cross_conversation: Optional[bool] = None,
    ) -> List[MemorySearchHit]:
        """Semantic search over conversation memory with strict (tenant_id, user_id) isolation."""
        if not tenant_id or not user_id or not (query_text or "").strip():
            return []

        k = int(top_k or memory_settings.MEMORY_TOP_K)
        min_sim = float(
            memory_settings.MEMORY_SIMILARITY_THRESHOLD
            if similarity_threshold is None
            else similarity_threshold
        )
        cross_conv = (
            memory_settings.MEMORY_CROSS_CONVERSATION_ENABLED
            if allow_cross_conversation is None
            else bool(allow_cross_conversation)
        )

        clauses: List[Dict[str, Any]] = [
            {"tenant_id": str(tenant_id)},
            {"user_id": str(user_id)},
        ]
        if not cross_conv and conversation_id:
            clauses.append({"conversation_id": str(conversation_id)})
        where_filter = {"$and": clauses}

        try:
            col = self._get_collection()
            count = col.count()
            if count <= 0:
                return []
            q_vec = self.embedder.embed_text(query_text.strip(), is_query=True)
            res = col.query(
                query_embeddings=[q_vec],
                n_results=min(k, count),
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.warning(
                "ChromaDB memory search degraded cleanly: tenant=%s conv=%s err=%s",
                tenant_id,
                conversation_id,
                exc,
            )
            return []

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        hits: List[MemorySearchHit] = []
        for idx, vid in enumerate(ids):
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            # Defense-in-depth tenant & user ownership check on returned metadata
            if str(meta.get("tenant_id")) != str(tenant_id) or str(meta.get("user_id")) != str(user_id):
                continue
            if not cross_conv and conversation_id and str(meta.get("conversation_id")) != str(conversation_id):
                continue

            dist = float(dists[idx]) if idx < len(dists) and dists[idx] is not None else 1.0
            similarity = max(0.0, min(1.0, 1.0 - dist))
            if similarity < min_sim:
                continue

            hits.append(
                MemorySearchHit(
                    vector_id=str(vid),
                    tenant_id=str(meta.get("tenant_id")),
                    user_id=str(meta.get("user_id")),
                    conversation_id=str(meta.get("conversation_id") or ""),
                    message_id=str(meta.get("message_id") or ""),
                    summary_id=meta.get("summary_id"),
                    memory_type=str(meta.get("memory_type") or "user_query"),
                    text=str(docs[idx] if idx < len(docs) and docs[idx] is not None else ""),
                    similarity=round(similarity, 4),
                    created_at=str(meta.get("created_at") or ""),
                )
            )

        hits.sort(key=lambda h: h.similarity, reverse=True)
        return hits[:k]

    def delete_conversation_memories(
        self,
        *,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
    ) -> bool:
        """Removes all ChromaDB memory embeddings for an owned conversation."""
        if not tenant_id or not user_id or not conversation_id:
            return False
        try:
            col = self._get_collection()
            col.delete(
                where={
                    "$and": [
                        {"tenant_id": str(tenant_id)},
                        {"user_id": str(user_id)},
                        {"conversation_id": str(conversation_id)},
                    ]
                }
            )
            return True
        except Exception as exc:
            logger.warning(
                "ChromaDB memory deletion warning (non-fatal): tenant=%s conv=%s err=%s",
                tenant_id,
                conversation_id,
                exc,
            )
            return False
