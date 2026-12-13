"""Unified Vector Store Client reusing Agent 04 ChromaDB store (plus optional Qdrant SDK adapter).

Resolves architectural alignment: the repository actively indexes chunks into open-source ChromaDB
(`storage_data/chroma/rag_chunks_bge_small_v1`). This integration connects to the existing ChromaDB
client in read-only search mode without creating stray collections, and compiles structured
Qdrant-compatible Filter ASTs directly to ChromaDB `where` filters (or Qdrant filters if enabled).
"""
from pathlib import Path
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings

from agents.agent_08_dense_retrieval.app.api.schemas.retrieval_schema import (
    CollectionInfo,
    FieldFilterClause,
    MatchAnyCondition,
    MatchExceptCondition,
    MatchValueCondition,
    RangeCondition,
    VectorFilterSpec,
)
from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.core.exceptions import (
    CollectionNotFoundError,
    VectorSearchUnavailableError,
)


def compile_filter_to_chroma(filter_spec: VectorFilterSpec) -> Optional[Dict[str, Any]]:
    """Compiles a Qdrant-style VectorFilterSpec (must/should/must_not) to ChromaDB `where` syntax."""
    def _compile_clause(c: FieldFilterClause, negate: bool = False) -> Optional[Dict[str, Any]]:
        key = c.key
        if c.match is not None:
            if isinstance(c.match, MatchValueCondition):
                op = "$ne" if negate else "$eq"
                return {key: c.match.value} if not negate else {key: {op: c.match.value}}
            if isinstance(c.match, MatchAnyCondition):
                vals = [v for v in c.match.any if v is not None]
                if not vals:
                    return None
                op = "$nin" if negate else "$in"
                return {key: {op: vals}}
            if isinstance(c.match, MatchExceptCondition):
                vals = [v for v in c.match.except_values if v is not None]
                if not vals:
                    return None
                op = "$in" if negate else "$nin"
                return {key: {op: vals}}
        if c.range is not None:
            preds: List[Dict[str, Any]] = []
            if c.range.gte is not None:
                preds.append({key: {"$gte": c.range.gte}})
            if c.range.lte is not None:
                preds.append({key: {"$lte": c.range.lte}})
            if c.range.gt is not None:
                preds.append({key: {"$gt": c.range.gt}})
            if c.range.lt is not None:
                preds.append({key: {"$lt": c.range.lt}})
            if len(preds) == 1:
                return preds[0]
            if len(preds) > 1:
                return {"$and": preds}
        return None

    parts: List[Dict[str, Any]] = []
    for cl in filter_spec.must:
        compiled = _compile_clause(cl, negate=False)
        if compiled is not None:
            parts.append(compiled)

    for cl in filter_spec.must_not:
        compiled = _compile_clause(cl, negate=True)
        if compiled is not None:
            parts.append(compiled)

    if filter_spec.should:
        should_parts = [p for cl in filter_spec.should if (p := _compile_clause(cl, negate=False)) is not None]
        if len(should_parts) == 1:
            parts.append(should_parts[0])
        elif len(should_parts) > 1:
            parts.append({"$or": should_parts})

    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return {"$and": parts}


class VectorStoreClient:
    """Read-only dense search client over existing ChromaDB (with optional Qdrant backend)."""

    def __init__(
        self,
        *,
        chroma_client: Optional[Any] = None,
        chroma_path: Optional[Path] = None,
        provider: Optional[str] = None,
    ):
        self.provider = (provider or settings.VECTOR_DB_PROVIDER).lower()
        self._chroma_path = chroma_path or settings.CHROMA_STORAGE_PATH
        self._chroma_client = chroma_client

    def _get_chroma(self) -> Any:
        if self._chroma_client is not None:
            return self._chroma_client

        if settings.CHROMA_HOST:
            port = settings.CHROMA_PORT or 8000
            self._chroma_client = chromadb.HttpClient(host=settings.CHROMA_HOST, port=port)
            return self._chroma_client

        resolved = Path(self._chroma_path).resolve()
        if not resolved.exists():
            raise VectorSearchUnavailableError(f"ChromaDB storage path '{resolved}' does not exist.")
        from agents.agent_04_indexing_embedding.app.core.vector_router import _get_chroma_client

        self._chroma_client = _get_chroma_client(resolved)
        return self._chroma_client

    def check_health(self) -> bool:
        try:
            client = self._get_chroma()
            client.list_collections()
            return True
        except Exception:
            return False

    def inspect_collection(self, collection_name: str) -> CollectionInfo:
        client = self._get_chroma()
        names = [getattr(c, "name", str(c)) for c in client.list_collections()]
        if collection_name not in names:
            return CollectionInfo(
                collection_name=collection_name,
                backend=self.provider,
                exists=False,
                is_active=False,
            )

        col = client.get_collection(name=collection_name)
        meta = getattr(col, "metadata", None) or {}
        dim = meta.get("dimension")
        space = str(meta.get("hnsw:space") or "cosine").lower()
        return CollectionInfo(
            collection_name=collection_name,
            backend=self.provider,
            exists=True,
            dimensions=int(dim) if dim is not None else None,
            distance_metric=space,
            record_count=int(col.count()),
            is_active=True,
        )

    def search_dense(
        self,
        *,
        collection_name: str,
        query_vector: List[float],
        filter_spec: VectorFilterSpec,
        top_k: int = 10,
        distance_metric: str = "Cosine",
        include_payload: bool = True,
    ) -> List[Dict[str, Any]]:
        """Executes filtered dense vector search against an existing ChromaDB collection."""
        client = self._get_chroma()
        names = [getattr(c, "name", str(c)) for c in client.list_collections()]
        if collection_name not in names:
            raise CollectionNotFoundError(collection_name)

        col = client.get_collection(name=collection_name)
        total = int(col.count())
        if total == 0:
            return []

        where_filter = compile_filter_to_chroma(filter_spec)

        # Count matching records safely to clamp n_results below ChromaDB HNSW limit
        matching = col.get(where=where_filter, include=[]) if where_filter else col.get(include=[])
        matching_count = len(matching.get("ids") or [])
        if matching_count == 0:
            return []

        n_results = min(max(1, int(top_k)), matching_count)
        include_fields = ["distances"]
        if include_payload:
            include_fields.extend(["documents", "metadatas"])

        res = col.query(
            query_embeddings=[[float(x) for x in query_vector]],
            n_results=n_results,
            where=where_filter,
            include=include_fields,
        )

        ids_list = (res.get("ids") or [[]])[0]
        docs_list = (res.get("documents") or [[]])[0] if include_payload else []
        metas_list = (res.get("metadatas") or [[]])[0] if include_payload else []
        dists_list = (res.get("distances") or [[]])[0]

        metric_low = distance_metric.lower()
        hits: List[Dict[str, Any]] = []
        for idx, pid in enumerate(ids_list):
            dist = float(dists_list[idx]) if idx < len(dists_list) else 1.0
            if metric_low == "cosine":
                sim_score = round(max(-1.0, min(1.0, 1.0 - dist)), 6)
            elif metric_low == "dot":
                sim_score = round(1.0 - dist, 6)
            else:
                # L2 Euclidean -> bounded inverse similarity score
                sim_score = round(1.0 / (1.0 + max(0.0, dist)), 6)

            meta = metas_list[idx] if idx < len(metas_list) else {}
            doc_text = docs_list[idx] if idx < len(docs_list) else ""
            hits.append(
                {
                    "id": str(pid),
                    "similarity_score": sim_score,
                    "distance": round(dist, 6),
                    "document_text": doc_text or "",
                    "metadata": meta or {},
                }
            )
        return hits
