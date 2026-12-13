"""Tenant-, Version- & Content-Hash-Isolated Reranking Cache Manager."""
import hashlib
import json
import threading
import time
from typing import Any, Optional, Tuple


class RerankCacheManager:
    """Thread-safe TTL cache binding tenant, query hash, chunk_id, content_hash & pinned model revisions."""

    def __init__(self, ttl_seconds: int = 300, max_entries: int = 4096):
        self.ttl_seconds = max(0, ttl_seconds)
        self.max_entries = max(32, max_entries)
        self._lock = threading.Lock()
        self._store: dict[str, Tuple[float, Any]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def build_key(
        *,
        tenant_id: str,
        original_query: str,
        chunk_id: str,
        content_hash: str,
        model_id: str,
        model_revision: str,
        tokenizer_revision: str,
        config_version: str,
    ) -> str:
        raw = json.dumps(
            {
                "t": tenant_id,
                "qh": hashlib.sha256(original_query.strip().encode("utf-8")).hexdigest()[:16],
                "c": chunk_id,
                "ch": content_hash,
                "m": model_id,
                "mr": model_revision,
                "tr": tokenizer_revision,
                "cv": config_version,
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
            exp, val = entry
            if now >= exp:
                del self._store[key]
                self.misses += 1
                return None
            self.hits += 1
            return val

    def set(self, key: str, value: Any) -> None:
        if self.ttl_seconds <= 0 or value is None:
            return
        with self._lock:
            if len(self._store) >= self.max_entries:
                oldest = next(iter(self._store))
                del self._store[oldest]
            self._store[key] = (time.monotonic() + self.ttl_seconds, value)

    def invalidate_all(self) -> None:
        with self._lock:
            self._store.clear()
