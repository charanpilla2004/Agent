"""Structured JSON Generation Logger (Never Logs API Keys or Raw Confidential Document Text)."""
import json
import logging
from typing import Any, Dict

logger = logging.getLogger("agent_14_grounded_answer_generation")


def log_generation_event(
    *,
    request_id: str,
    tenant_id: str,
    trace_id: str,
    provider: str,
    model: str,
    status: str,
    grounding_score: float,
    citation_coverage: float,
    retry_count: int,
    fallback_used: bool,
    latency_ms: float,
) -> None:
    payload: Dict[str, Any] = {
        "event": "agent_14_generation_event",
        "request_id": request_id,
        "tenant_id": tenant_id,
        "trace_id": trace_id,
        "provider": provider,
        "model": model,
        "status": status,
        "grounding_score": round(grounding_score, 4),
        "citation_coverage": round(citation_coverage, 4),
        "retry_count": retry_count,
        "fallback_used": fallback_used,
        "latency_ms": round(latency_ms, 2),
    }
    logger.info(json.dumps(payload, sort_keys=True))
