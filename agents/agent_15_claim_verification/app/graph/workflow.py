"""LangGraph-Compatible Conditional Verification State Graph Runner (Sync & Async)."""
from __future__ import annotations

import time
from typing import Callable, Optional
from sqlalchemy.orm import Session

from agents.agent_15_claim_verification.app.api.schemas.request import Agent15VerifyRequest
from agents.agent_15_claim_verification.app.api.schemas.response import Agent15VerificationReport
from agents.agent_15_claim_verification.app.graph.edges import (
    route_after_decision,
    route_after_regeneration,
    route_after_security,
)
from agents.agent_15_claim_verification.app.graph.nodes import (
    make_verify_claims_node,
    node_apply_regeneration,
    node_decision_and_report,
    node_extract_and_validate_citations,
    node_intake_and_security,
)
from agents.agent_15_claim_verification.app.graph.state import VerificationGraphState
from agents.agent_15_claim_verification.app.services.verification_service import ClaimVerificationService


class Agent15VerificationWorkflow:
    """Explicit state-graph engine executing all conditional verification & bounded correction edges."""

    def __init__(self, service: Optional[ClaimVerificationService] = None) -> None:
        self.service = service or ClaimVerificationService()
        self._verify_claims_node = make_verify_claims_node(self.service)

    def run(
        self,
        *,
        request: Agent15VerifyRequest,
        verified_tenant_id: str,
        db_session: Optional[Session] = None,
        regenerator: Optional[Callable[[Agent15VerifyRequest, Agent15VerificationReport], str]] = None,
    ) -> Agent15VerificationReport:
        state: VerificationGraphState = {
            "request": request,
            "verified_tenant_id": verified_tenant_id,
            "db_session": db_session,
            "regenerator": regenerator,
            "attempt": int(request.regeneration_attempt),
            "start_time": time.perf_counter(),
            "stage_history": [],
        }

        state = node_intake_and_security(state)
        next_step = route_after_security(state)

        max_loops = max(1, request.verification_config.max_regeneration_attempts + 2)
        loop_guard = 0
        while loop_guard < max_loops:
            loop_guard += 1
            if next_step == "extract_and_citations":
                state = node_extract_and_validate_citations(state)
                state = self._verify_claims_node(state)
                state = node_decision_and_report(state)
            elif next_step == "decision_gate":
                state = node_decision_and_report(state)
            else:
                break

            after_dec = route_after_decision(state)
            if after_dec == "apply_regeneration":
                state = node_apply_regeneration(state)
                after_regen = route_after_regeneration(state)
                if after_regen == "extract_and_citations":
                    next_step = "extract_and_citations"
                    continue
                break
            break

        return state["report"]
