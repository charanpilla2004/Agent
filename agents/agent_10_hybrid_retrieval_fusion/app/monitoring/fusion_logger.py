"""Privacy-Preserving Structured Fusion Logger for Agent 10."""
import hashlib
import json
import logging
from typing import Any, Dict, List

logger = logging.getLogger("agent_10_hybrid_retrieval_fusion.audit")


def log_fusion_event(
    *,
    request_id: str,
    tenant_id: str,
    trace_id: str,
    algorithm: str,
    config_version: str,
    rrf_k: int,
    weights: Dict[str, float],
    query_count: int,
    dense_result_count: int,
    sparse_result_count: int,
    unique_candidate_count: int,
    duplicate_count: int,
    final_candidate_count: int,
    fusion_latency_ms: float,
    partial_results: bool,
    failure_reasons: List[str],
    user_id: str = "system",
) -> None:
    """Emits structured audit logs without confidential chunk contents or user tokens."""
    payload: Dict[str, Any] = {
        "event": "agent10_hybrid_fusion",
        "request_id": request_id,
        "tenant_id": tenant_id,
        "user_hash": hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16],
        "trace_id": trace_id,
        "algorithm": algorithm,
        "configuration_version": config_version,
        "rrf_k": rrf_k,
        "weights": weights,
        "query_count": query_count,
        "dense_result_count": dense_result_count,
        "sparse_result_count": sparse_result_count,
        "unique_candidate_count": unique_candidate_count,
        "duplicate_count": duplicate_count,
        "final_candidate_count": final_candidate_count,
        "fusion_latency_ms": round(fusion_latency_ms, 2),
        "partial_results": partial_results,
        "failure_reasons": failure_reasons,
    }
    logger.info(json.dumps(payload, sort_keys=True))
