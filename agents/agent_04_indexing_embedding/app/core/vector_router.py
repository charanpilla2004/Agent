"""Step 8, 9, 11: Open-Source ChromaDB Vector Store Router & Persistence Engine.
Routes indexing, cosine similarity search, point retrieval, version lifecycle,
and tenant-scoped deletion to persistent ChromaDB (with SQLite vector_points audit mirror).
"""
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional
import chromadb

from agents.agent_04_indexing_embedding.app.config import settings
from agents.agent_04_indexing_embedding.app.core.collection_manager import (
    CollectionConfig,
    CollectionManager,
)

logger = logging.getLogger(__name__)

_JSON_META_PREFIX = "__json_"
_CHROMA_CLIENT_CACHE: Dict[str, Any] = {}


def _get_chroma_client(chroma_dir: Path) -> Any:
    """Returns cached ChromaDB PersistentClient (or HttpClient when CHROMA_HOST is configured)."""
    if settings.chroma_host:
        port = settings.chroma_port or 8000
        key = f"http://{settings.chroma_host}:{port}"
        if key not in _CHROMA_CLIENT_CACHE:
            _CHROMA_CLIENT_CACHE[key] = chromadb.HttpClient(host=settings.chroma_host, port=port)
            logger.info("Connected to ChromaDB server at %s", key)
        return _CHROMA_CLIENT_CACHE[key]

    resolved = str(chroma_dir.resolve())
    if resolved not in _CHROMA_CLIENT_CACHE:
        chroma_dir.mkdir(parents=True, exist_ok=True)
        _CHROMA_CLIENT_CACHE[resolved] = chromadb.PersistentClient(path=resolved)
        logger.info("Initialized persistent ChromaDB store at %s", resolved)
    return _CHROMA_CLIENT_CACHE[resolved]


def _flatten_metadata(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Converts a nested payload dict into ChromaDB-compatible scalar metadata."""
    meta: Dict[str, Any] = {}
    for k, v in (payload or {}).items():
        if v is None:
            continue
        if isinstance(v, (bool, int, float, str)):
            meta[k] = v
        else:
            meta[f"{_JSON_META_PREFIX}{k}"] = json.dumps(v)
    return meta


def _restore_payload(metadata: Optional[Dict[str, Any]], document_text: Optional[str] = None) -> Dict[str, Any]:
    """Restores full payload dictionary from ChromaDB scalar metadata."""
    restored: Dict[str, Any] = {}
    for k, v in (metadata or {}).items():
        if k.startswith(_JSON_META_PREFIX):
            orig_key = k[len(_JSON_META_PREFIX):]
            try:
                restored[orig_key] = json.loads(v)
            except Exception:
                restored[orig_key] = v
        else:
            restored[k] = v
    if document_text is not None and "text" not in restored:
        restored["text"] = document_text
    return restored


def _build_where_filter(clauses: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class VectorStoreRouter:
    """Production vector store router backed by open-source ChromaDB + SQLite audit mirror."""

    def __init__(self, db_path: Optional[Path] = None, chroma_path: Optional[Path] = None):
        self.db_path = db_path or settings.sqlite_db_path
        self.chroma_dir = chroma_path or settings.chroma_storage_path
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.collection_manager = CollectionManager(
            CollectionConfig(
                collection_name=settings.collection_name,
                dimension=settings.embedding_dimension,
                distance="Cosine",
            )
        )
        self._chroma_client = _get_chroma_client(self.chroma_dir)

    def _get_connection(self) -> sqlite3.Connection:
        """Acquires a SQLite connection with WAL mode for audit mirror queries."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        return conn

    def _ensure_sqlite_mirror(self) -> None:
        conn = self._get_connection()
        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS vector_points (
                        point_id TEXT PRIMARY KEY,
                        collection_name TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        document_id TEXT NOT NULL,
                        document_version INTEGER NOT NULL DEFAULT 1,
                        index_version TEXT NOT NULL DEFAULT 'v1',
                        chunk_id TEXT NOT NULL,
                        dense_vector TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        is_active BOOLEAN NOT NULL DEFAULT 1,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_vec_coll_tenant ON vector_points(collection_name, tenant_id);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_vec_doc_ver ON vector_points(document_id, document_version, is_active);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_vec_chunk ON vector_points(chunk_id);")
        finally:
            conn.close()

    def ensure_collection(self, collection_name: str, dimension: int = 384, distance: str = "Cosine") -> Any:
        """Ensures ChromaDB collection (cosine HNSW space) and SQLite audit table exist."""
        collection = self._chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine", "dimension": int(dimension)},
        )
        self._ensure_sqlite_mirror()
        return collection

    def upsert_points(self, collection_name: str, points: List[Dict[str, Any]]) -> int:
        """Atomically upserts vector points into ChromaDB and syncs the SQLite audit mirror."""
        if not points:
            return 0

        collection = self.ensure_collection(collection_name)

        ids: List[str] = []
        embeddings: List[List[float]] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for p in points:
            payload = p.get("payload", {}) or {}
            ids.append(str(p["id"]))
            embeddings.append([float(x) for x in p["vector"]])
            documents.append(str(payload.get("text") or payload.get("embedding_text") or ""))
            metadatas.append(_flatten_metadata(payload))

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        # Mirror metadata & vectors to SQLite vector_points for relational admin stats
        conn = self._get_connection()
        upserted_count = 0
        try:
            with conn:
                for p in points:
                    pid = p["id"]
                    vec = p["vector"]
                    payload = p.get("payload", {})
                    tenant_id = payload.get("tenant_id", "default_tenant")
                    document_id = payload.get("document_id", "")
                    doc_ver = int(payload.get("document_version", 1))
                    idx_ver = str(payload.get("index_version", "v1"))
                    chunk_id = payload.get("chunk_id", "")
                    is_active = bool(payload.get("is_active", True))

                    conn.execute("""
                        INSERT OR REPLACE INTO vector_points (
                            point_id, collection_name, tenant_id, document_id,
                            document_version, index_version, chunk_id,
                            dense_vector, payload, is_active, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    """, (
                        pid,
                        collection_name,
                        tenant_id,
                        document_id,
                        doc_ver,
                        idx_ver,
                        chunk_id,
                        json.dumps(vec),
                        json.dumps(payload),
                        1 if is_active else 0,
                    ))
                    upserted_count += 1
        finally:
            conn.close()

        return upserted_count

    def search(
        self,
        collection_name: str,
        query_vector: List[float],
        tenant_id: Optional[str] = None,
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Performs cosine similarity search in ChromaDB filtered strictly by tenant_id and active version."""
        collection = self.ensure_collection(collection_name)
        total_in_collection = collection.count()
        if total_in_collection == 0:
            return []

        clauses: List[Dict[str, Any]] = [{"is_active": True}]
        if tenant_id:
            clauses.append({"tenant_id": tenant_id})
        if filter_dict:
            for fk, fv in filter_dict.items():
                if isinstance(fv, (bool, int, float, str)):
                    clauses.append({fk: fv})
        where_filter = _build_where_filter(clauses)

        # Clamp n_results to matching records so ChromaDB HNSW never errors on small collections
        matching = collection.get(where=where_filter, include=[])
        matching_count = len(matching.get("ids") or [])
        if matching_count == 0:
            return []

        n_results = min(max(1, int(top_k)), matching_count)
        res = collection.query(
            query_embeddings=[[float(x) for x in query_vector]],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (res.get("ids") or [[]])[0]
        docs_list = (res.get("documents") or [[]])[0]
        metas_list = (res.get("metadatas") or [[]])[0]
        dists_list = (res.get("distances") or [[]])[0]

        results: List[Dict[str, Any]] = []
        for idx, pid in enumerate(ids_list):
            dist = float(dists_list[idx]) if idx < len(dists_list) else 1.0
            score = round(max(-1.0, min(1.0, 1.0 - dist)), 4)
            doc_text = docs_list[idx] if idx < len(docs_list) else ""
            meta = metas_list[idx] if idx < len(metas_list) else {}
            results.append({
                "id": pid,
                "score": score,
                "payload": _restore_payload(meta, doc_text),
            })

        return results

    def count(
        self,
        collection_name: str,
        tenant_id: Optional[str] = None,
        document_id: Optional[str] = None,
        is_active: Optional[bool] = True,
    ) -> int:
        """Counts vector points in ChromaDB matching the given tenant/document/version filters."""
        collection = self.ensure_collection(collection_name)
        clauses: List[Dict[str, Any]] = []
        if tenant_id:
            clauses.append({"tenant_id": tenant_id})
        if document_id:
            clauses.append({"document_id": document_id})
        if is_active is not None:
            clauses.append({"is_active": bool(is_active)})

        where_filter = _build_where_filter(clauses)
        got = collection.get(where=where_filter, include=[]) if where_filter else collection.get(include=[])
        return len(got.get("ids") or [])

    def get_points(self, collection_name: str, point_ids: List[str]) -> List[Dict[str, Any]]:
        """Retrieves points by their point IDs from ChromaDB."""
        if not point_ids:
            return []
        collection = self.ensure_collection(collection_name)
        got = collection.get(ids=point_ids, include=["embeddings", "metadatas", "documents"])
        ids_list = got.get("ids") or []
        embs_list = got.get("embeddings")
        metas_list = got.get("metadatas") or []
        docs_list = got.get("documents") or []

        output: List[Dict[str, Any]] = []
        for idx, pid in enumerate(ids_list):
            meta = metas_list[idx] if idx < len(metas_list) else {}
            doc_text = docs_list[idx] if idx < len(docs_list) else ""
            vec = embs_list[idx] if embs_list is not None and idx < len(embs_list) else []
            if hasattr(vec, "tolist"):
                vec = vec.tolist()
            restored = _restore_payload(meta, doc_text)
            output.append({
                "id": pid,
                "vector": [float(x) for x in vec],
                "payload": restored,
                "is_active": bool(restored.get("is_active", True)),
            })
        return output

    def deactivate_previous_versions(
        self,
        collection_name: str,
        tenant_id: str,
        document_id: str,
        current_version: int,
    ) -> int:
        """Step 11: Marks earlier versions of a document as is_active = False in ChromaDB & SQLite."""
        collection = self.ensure_collection(collection_name)
        where_filter = _build_where_filter([
            {"tenant_id": tenant_id},
            {"document_id": document_id},
            {"document_version": {"$lt": int(current_version)}},
            {"is_active": True},
        ])
        got = collection.get(where=where_filter, include=["metadatas"])
        old_ids = got.get("ids") or []
        old_metas = got.get("metadatas") or []

        updated_count = len(old_ids)
        if old_ids:
            new_metas = [{**(m or {}), "is_active": False} for m in old_metas]
            collection.update(ids=old_ids, metadatas=new_metas)

        # Keep SQLite audit mirror in sync
        conn = self._get_connection()
        try:
            with conn:
                conn.execute("""
                    UPDATE vector_points
                    SET is_active = 0
                    WHERE collection_name = ?
                      AND tenant_id = ?
                      AND document_id = ?
                      AND document_version < ?
                      AND is_active = 1
                """, (collection_name, tenant_id, document_id, current_version))
        finally:
            conn.close()

        logger.info(
            "Deactivated %d previous ChromaDB vector points for doc %s (newer version: %d)",
            updated_count, document_id, current_version
        )
        return updated_count

    def delete_document_points(
        self,
        collection_name: str,
        tenant_id: str,
        document_id: str,
    ) -> None:
        """Deletes all ChromaDB & SQLite vector points belonging to a deleted document."""
        collection = self.ensure_collection(collection_name)
        where_filter = _build_where_filter([
            {"tenant_id": tenant_id},
            {"document_id": document_id},
        ])
        try:
            collection.delete(where=where_filter)
        except Exception as e:
            logger.warning("ChromaDB delete warning for doc %s: %s", document_id, e)

        conn = self._get_connection()
        try:
            with conn:
                conn.execute(
                    "DELETE FROM vector_points WHERE collection_name = ? AND tenant_id = ? AND document_id = ?",
                    (collection_name, tenant_id, document_id),
                )
        finally:
            conn.close()
