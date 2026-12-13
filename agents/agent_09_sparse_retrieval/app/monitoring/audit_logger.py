"""Privacy-Preserving Structured Audit Logging for Agent 9."""
import hashlib
import json
import logging
from typing import Any, Dict

logger = logging.getLogger("agent_09_sparse_retrieval.audit")


def _hash_id(val: str) -> str:
    return hashlib.sha256((val or "anon").encode("utf-8")).hexdigest()[:16]


def log_sparse_audit(
    *,
    request_id: str,
    retrieval_id: str,
    trace_id: str,
    tenant_id: str,
    user_id: str,
    index_name: str,
    status: str,
    queries_count: int,
    final_candidates: int,
    latency_ms: float,
) -> None:
    """Logs operational telemetry without confidential document text or user tokens."""
    payload: Dict[str, Any] = {
        "event": "agent09_sparse_retrieval",
        "request_id": request_id,
        "retrieval_id": retrieval_id,
        "trace_id": trace_id,
        "tenant_id": tenant_id,
        "user_hash": _hash_id(user_id),
        "index_name": index_name,
        "status": status,
        "queries_count": queries_count,
        "final_candidates": final_candidates,
        "latency_ms": round(latency_ms, 2),
    }
    logger.info(json.dumps(payload, sort_keys=True))
