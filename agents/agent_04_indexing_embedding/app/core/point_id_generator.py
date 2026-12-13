"""Step 7: Deterministic Vector Point ID & Payload Generation.
Uses RFC 4122 UUIDv5 hashing to generate deterministic vector IDs and rich metadata payloads.
"""
from datetime import datetime, timezone
from typing import Any, Dict, Optional
import uuid

# Fixed UUIDv5 namespace for multi-agent RAG vector points
NAMESPACE_RAG_VECTORS = uuid.UUID("c4f4a382-771c-4b55-a01f-0e4f55e0921a")


class PointIdGenerator:
    """Generates idempotent, deterministic UUIDv5 identifiers and payloads for vector records."""

    @staticmethod
    def generate_point_id(
        tenant_id: str,
        document_id: str,
        document_version: int,
        chunk_id: str,
        index_version: str = "v1",
    ) -> str:
        """Constructs a deterministic UUIDv5 string from the composite entity keys."""
        composite_key = f"{tenant_id}:{document_id}:{document_version}:{chunk_id}:{index_version}"
        return str(uuid.uuid5(NAMESPACE_RAG_VECTORS, composite_key))

    @classmethod
    def build_payload(
        cls,
        chunk_id: str,
        document_id: str,
        tenant_id: str = "default_tenant",
        document_version: int = 1,
        index_version: str = "v1",
        text: str = "",
        embedding_text: str = "",
        document_title: Optional[str] = None,
        page_number: Optional[int] = None,
        section: Optional[str] = None,
        source_type: Optional[str] = "pdf",
        token_count: int = 0,
        content_hash: str = "",
        bm25_tokens: Optional[Dict[str, int]] = None,
        is_active: bool = True,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Constructs the canonical ChromaDB search metadata payload."""
        point_id = cls.generate_point_id(
            tenant_id=tenant_id,
            document_id=document_id,
            document_version=document_version,
            chunk_id=chunk_id,
            index_version=index_version,
        )

        payload: Dict[str, Any] = {
            "point_id": point_id,
            "chunk_id": chunk_id,
            "tenant_id": tenant_id,
            "document_id": document_id,
            "document_version": document_version,
            "index_version": index_version,
            "text": text,
            "embedding_text": embedding_text or text,
            "document_title": document_title or "",
            "page_number": page_number if page_number is not None else 1,
            "section": section or "",
            "source_type": source_type or "pdf",
            "token_count": token_count,
            "content_hash": content_hash,
            "bm25_tokens": bm25_tokens or {},
            "is_active": is_active,
            "indexed_at": datetime.now(timezone.utc).isoformat(),
        }

        if extra_metadata:
            payload["custom_metadata"] = extra_metadata

        return payload
