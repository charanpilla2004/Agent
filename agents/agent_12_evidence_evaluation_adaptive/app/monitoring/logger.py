"""PII-Safe Structured Evaluation Audit Logger for Agent 12."""
import json
import logging
from typing import Any, Dict, List

logger = logging.getLogger("agent_12_evidence_evaluation_adaptive")


def log_evaluation_audit(
    *,
    evaluation_id: str,
    request_id: str,
    tenant_id: str,
    retrieval_round: int,
    decision: str,
    crag_label: str,
    sufficiency_score: float,
    hard_gates: List[str],
    contradiction_count: int,
    selected_ids: List[str],
    latency_ms: float,
    trace_id: str,
) -> None:
    """Logs non-sensitive metadata & IDs only (never logs raw document text or secrets)."""
    payload: Dict[str, Any] = {
        "event": "agent_12_evaluation_completed",
        "evaluation_id": evaluation_id,
        "request_id": request_id,
        "tenant_id": tenant_id,
        "trace_id": trace_id,
        "retrieval_round": retrieval_round,
        "decision": decision,
        "crag_label": crag_label,
        "sufficiency_score": round(sufficiency_score, 4),
        "hard_gates": hard_gates,
        "contradiction_count": contradiction_count,
        "selected_evidence_count": len(selected_ids),
        "latency_ms": round(latency_ms, 2),
    }
    logger.info(json.dumps(payload, sort_keys=True))
