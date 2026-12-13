"""Tenant- and Authorization-Scoped In-Memory TTL Cache for Agent 8."""
import hashlib
import json
import threading
import time
from typing import Any, Optional, Tuple


class TenantScopedCache:
    """Thread-safe TTL cache whose keys always bind tenant_id & authorization scope."""

    def __init__(self, ttl_seconds: int = 300, max_entries: int = 2048):
        self.ttl_seconds = max(0, ttl_seconds)
        self.max_entries = max(16, max_entries)
        self._lock = threading.Lock()
        self._store: dict[str, Tuple[float, Any]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def build_embedding_key(
        *,
        tenant_id: str,
        model_id: str,
        model_version: str,
        query_text: str,
    ) -> str:
        raw = json.dumps(
            {
                "k": "emb",
                "t": tenant_id,
                "m": model_id,
                "v": model_version,
                "q": query_text,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def build_search_key(
        *,
        tenant_id: str,
        user_id: str,
        roles: tuple[str, ...],
        kb_ids: list[str],
        collection_name: str,
        query_text: str,
        top_k: int,
        filters_hash: str,
    ) -> str:
        raw = json.dumps(
            {
                "k": "search",
                "t": tenant_id,
                "u": user_id,
                "r": list(roles),
                "kb": sorted(kb_ids),
                "c": collection_name,
                "q": query_text,
                "k_val": top_k,
                "f": filters_hash,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        if self.ttl_seconds <= 0:
            self.misses += 1
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self.hits += 1
            return value

    def set(self, key: str, value: Any) -> None:
        if self.ttl_seconds <= 0:
            return
        with self._lock:
            if len(self._store) >= self.max_entries:
                # Evict oldest item
                oldest_key = next(iter(self._store))
                del self._store[oldest_key]
            self._store[key] = (time.monotonic() + self.ttl_seconds, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
