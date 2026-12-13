"""Privacy-Preserving Structured JSON Audit Logger for Agent 8."""
import hashlib
import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger("agent_08_dense_retrieval.audit")


def hash_identifier(value: Optional[str]) -> str:
    if not value:
        return "anon"
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]


def log_retrieval_audit(
    *,
    request_id: str,
    retrieval_id: str,
    trace_id: Optional[str],
    tenant_id: str,
    user_id: str,
    collection_name: str,
    embedding_model: str,
    status: str,
    queries_count: int,
    final_candidates_count: int,
    latency_ms: float,
    applied_kb_ids: Optional[List[str]] = None,
    warnings: Optional[List[str]] = None,
) -> None:
    """Emits structured telemetry without raw chunk contents, user tokens, or confidential text."""
    payload: Dict[str, Any] = {
        "event": "agent08_dense_retrieval",
        "request_id": request_id,
        "retrieval_id": retrieval_id,
        "trace_id": trace_id or "",
        "tenant_id": tenant_id,
        "user_hash": hash_identifier(user_id),
        "collection": collection_name,
        "embedding_model": embedding_model,
        "status": status,
        "queries_count": queries_count,
        "final_candidates": final_candidates_count,
        "latency_ms": round(latency_ms, 2),
        "kb_count": len(applied_kb_ids or []),
        "warnings_count": len(warnings or []),
    }
    logger.info(json.dumps(payload, sort_keys=True))
