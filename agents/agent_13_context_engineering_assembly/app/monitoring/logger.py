"""PII-Safe Structured Context Assembly Logger for Agent 13."""
import json
import logging
from typing import Any, Dict

logger = logging.getLogger("agent_13_context_engineering_assembly")


def log_context_audit(
    *,
    request_id: str,
    context_id: str,
    trace_id: str,
    tenant_id: str,
    status: str,
    input_count: int,
    final_count: int,
    conflict_count: int,
    total_tokens: int,
    token_budget: int,
    latency_ms: float,
) -> None:
    """Logs non-sensitive context assembly telemetry (never logs raw document text or secrets)."""
    payload: Dict[str, Any] = {
        "event": "agent_13_context_assembled",
        "request_id": request_id,
        "context_id": context_id,
        "trace_id": trace_id,
        "tenant_id": tenant_id,
        "status": status,
        "input_evidence_count": input_count,
        "final_evidence_count": final_count,
        "conflict_count": conflict_count,
        "total_tokens": total_tokens,
        "token_budget": token_budget,
        "budget_utilization": round(total_tokens / max(1, token_budget), 4),
        "latency_ms": round(latency_ms, 2),
    }
    logger.info(json.dumps(payload, sort_keys=True))
