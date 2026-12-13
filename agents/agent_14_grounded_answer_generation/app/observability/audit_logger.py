"""Immutable Model, Prompt & Security Audit Logger for Agent 14."""
import json
import logging
from typing import Any, Dict

audit_logger = logging.getLogger("agent_14_audit")


def log_generation_audit_record(
    *,
    request_id: str,
    tenant_id: str,
    user_id: str | None,
    context_package_id: str,
    provider: str,
    model: str,
    prompt_version: str,
    prompt_hash: str,
    status: str,
    validation_passed: bool,
    trace_id: str,
) -> None:
    """Logs immutable generation provenance (never logs credentials or sensitive text)."""
    rec: Dict[str, Any] = {
        "audit_event": "agent_14_generation_audit",
        "request_id": request_id,
        "tenant_id": tenant_id,
        "user_id": user_id,
        "context_package_id": context_package_id,
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "prompt_hash": prompt_hash,
        "status": status,
        "validation_passed": validation_passed,
        "trace_id": trace_id,
    }
    audit_logger.info(json.dumps(rec, sort_keys=True))
