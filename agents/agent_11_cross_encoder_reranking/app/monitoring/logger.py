"""Privacy-Safe Structured Audit Logger for Agent 11."""
import json
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger("agent_11_cross_encoder_reranking.audit")


def log_rerank_audit(
    *,
    request_id: str,
    tenant_id: str,
    agent_id: str,
    candidate_count: int,
    valid_candidate_count: int,
    deduplicated_count: int,
    model_id: str,
    model_revision: str,
    batch_count: int,
    inference_latency_ms: float,
    reranking_latency_ms: float,
    threshold_filtered_count: int,
    selected_count: int,
    fallback_used: bool,
    error_code: Optional[str],
    final_status: str,
) -> None:
    """Emits structured operational telemetry without raw candidate text or user tokens."""
    payload: Dict[str, Any] = {
        "event": "agent11_cross_encoder_rerank",
        "request_id": request_id,
        "tenant_id": tenant_id,
        "agent_id": agent_id,
        "candidate_count": candidate_count,
        "valid_candidate_count": valid_candidate_count,
        "deduplicated_count": deduplicated_count,
        "model_id": model_id,
        "model_revision": model_revision,
        "batch_count": batch_count,
        "inference_latency_ms": round(inference_latency_ms, 2),
        "reranking_latency_ms": round(reranking_latency_ms, 2),
        "threshold_filtered_count": threshold_filtered_count,
        "selected_count": selected_count,
        "fallback_used": fallback_used,
        "error_code": error_code,
        "final_status": final_status,
    }
    logger.info(json.dumps(payload, sort_keys=True))
