"""Conditional Routing Edges for Agent 15 Verification Graph."""
from __future__ import annotations

from agents.agent_15_claim_verification.app.graph.state import VerificationGraphState
from agents.agent_15_claim_verification.app.models.enums import OverallVerificationStatus


def route_after_security(state: VerificationGraphState) -> str:
    sec_events = state.get("security_events") or []
    ev_by_chunk = state.get("evidence_by_chunk") or {}
    if sec_events and not ev_by_chunk:
        return "decision_gate"
    return "extract_and_citations"


def route_after_decision(state: VerificationGraphState) -> str:
    req = state["request"]
    report = state["report"]
    regenerator = state.get("regenerator")
    max_attempts = req.verification_config.max_regeneration_attempts
    attempt = int(state.get("attempt", 0))

    if (
        regenerator is not None
        and report.overall_status in {OverallVerificationStatus.NEEDS_CORRECTION, OverallVerificationStatus.CONFLICTING_EVIDENCE}
        and report.correction_instructions is not None
        and attempt < max_attempts
    ):
        return "apply_regeneration"
    return "end"


def route_after_regeneration(state: VerificationGraphState) -> str:
    if state.get("regenerator") is None:
        return "end"
    return "extract_and_citations"
