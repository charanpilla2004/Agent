"""Verification Report Assembly Service."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from agents.agent_15_claim_verification.app.api.schemas.claim import (
    CitationValidationResultItem,
    ClaimVerificationResult,
    ConflictPreservationItem,
    CorrectionRequestPayload,
    DateVerificationDetail,
    EntityVerificationDetail,
    NumericalVerificationDetail,
    OmittedExceptionDetail,
    SpanReference,
)
from agents.agent_15_claim_verification.app.api.schemas.response import Agent15VerificationReport
from agents.agent_15_claim_verification.app.core.decision_engine import DecisionOutcome


class ReportService:
    """Constructs the canonical Agent15VerificationReport from stage outputs."""

    @staticmethod
    def build_report(
        *,
        request_id: str,
        tenant_id: str,
        knowledge_base_id: Optional[str],
        trace_id: str,
        verified_answer: str,
        regeneration_count: int,
        decision: DecisionOutcome,
        claim_results: List[ClaimVerificationResult],
        citation_results: List[CitationValidationResultItem],
        conflicts: List[ConflictPreservationItem],
        exceptions: List[OmittedExceptionDetail],
        correction_payload: Optional[CorrectionRequestPayload],
        security_events: List[str],
        audit_trail: List[Dict[str, Any]],
        metrics: Dict[str, Any],
    ) -> Agent15VerificationReport:
        all_supporting: List[SpanReference] = []
        all_contradictory: List[SpanReference] = []
        numerical_results: List[NumericalVerificationDetail] = []
        date_results: List[DateVerificationDetail] = []
        entity_results: List[EntityVerificationDetail] = []

        for cr in claim_results:
            all_supporting.extend(cr.supporting_spans)
            all_contradictory.extend(cr.contradictory_spans)
            if cr.numerical_check is not None:
                numerical_results.append(cr.numerical_check)
            if cr.date_check is not None:
                date_results.append(cr.date_check)
            if cr.entity_check is not None:
                entity_results.append(cr.entity_check)

        return Agent15VerificationReport(
            request_id=request_id,
            tenant_id=tenant_id,
            knowledge_base_id=knowledge_base_id,
            trace_id=trace_id,
            overall_status=decision.overall_status,
            next_action=decision.next_action,
            confidence=decision.confidence,
            severity=decision.severity,
            regeneration_count=regeneration_count,
            verified_answer=verified_answer,
            claim_results=claim_results,
            citation_results=citation_results,
            supporting_spans=all_supporting,
            contradictory_spans=all_contradictory,
            numerical_results=numerical_results,
            date_results=date_results,
            entity_results=entity_results,
            exception_results=exceptions,
            conflicts=conflicts,
            correction_instructions=correction_payload,
            warnings=decision.warnings,
            security_events=security_events,
            audit_trail=audit_trail,
            metrics=metrics,
        )
