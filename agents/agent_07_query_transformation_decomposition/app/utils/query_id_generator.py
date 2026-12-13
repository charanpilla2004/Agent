"""Deterministic & stable query ID generator for Agent 7 lineage tracking."""
import hashlib


class QueryIdGenerator:
    """Produces stable, deterministic identifiers tied to request_id and lineage role."""

    @staticmethod
    def original_id(request_id: str) -> str:
        return f"Q-{request_id}-ORIG"

    @staticmethod
    def next_id(request_id: str, prefix: str, seq: int, query_text: str = "") -> str:
        digest = hashlib.sha1(f"{request_id}:{prefix}:{seq}:{query_text}".encode("utf-8")).hexdigest()[:6]
        return f"Q-{request_id}-{prefix.upper()}-{seq:03d}-{digest}"
