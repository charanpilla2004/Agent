"""Graph Nodes Implementing Agent 15 Modular Verification Stages."""
from __future__ import annotations

import time
import uuid

from agents.agent_15_claim_verification.app.core.claim_extractor import ClaimExtractor
from agents.agent_15_claim_verification.app.core.conflict_detector import ConflictDetector
from agents.agent_15_claim_verification.app.core.correction_manager import CorrectionManager
from agents.agent_15_claim_verification.app.core.decision_engine import VerificationDecisionEngine
from agents.agent_15_claim_verification.app.graph.state import VerificationGraphState
from agents.agent_15_claim_verification.app.models.enums import (
    CitationValidationStatus,
    ClaimVerdict,
    OverallVerificationStatus,
)
from agents.agent_15_claim_verification.app.repositories.citation_repository import VerificationRepository
from agents.agent_15_claim_verification.app.security.tenant_validator import TenantValidator
from agents.agent_15_claim_verification.app.services.citation_service import CitationService
from agents.agent_15_claim_verification.app.services.evidence_service import EvidenceService
from agents.agent_15_claim_verification.app.services.report_service import ReportService
from agents.agent_15_claim_verification.app.services.verification_service import ClaimVerificationService


def node_intake_and_security(state: VerificationGraphState) -> VerificationGraphState:
    req = state["request"]
    verified_tenant = state["verified_tenant_id"]
    TenantValidator.validate_request_tenant(
        request=req,
        verified_tenant_id=verified_tenant,
    )
    auth_kbs = req.authorized_kb_ids or ([req.knowledge_base_id] if req.knowledge_base_id else [])
    prep = EvidenceService.prepare_evidence(
        tenant_id=verified_tenant,
        authorized_kb_ids=auth_kbs,
        user_roles=req.user_roles,
        evidence=req.evidence,
        request_doc_metadata=req.document_metadata,
        db_session=state.get("db_session"),
    )
    history = list(state.get("stage_history") or [])
    history.extend(["intake_validation", "security_tenant_check"])
    return {
        **state,
        "trace_id": state.get("trace_id") or req.trace_id or f"TRACE-{uuid.uuid4().hex[:10]}",
        "evidence_by_chunk": prep.evidence_by_chunk,
        "document_metadata_map": prep.document_metadata_map,
        "document_versions": prep.document_versions,
        "evidence_hashes": prep.evidence_hashes,
        "security_events": prep.security_events,
        "stage_history": history,
    }


def node_extract_and_validate_citations(state: VerificationGraphState) -> VerificationGraphState:
    req = state["request"]
    verified_tenant = state["verified_tenant_id"]
    auth_kbs = req.authorized_kb_ids or ([req.knowledge_base_id] if req.knowledge_base_id else [])
    claims = ClaimExtractor.extract(
        generated_answer=req.generated_answer,
        structured_claims=req.structured_claims,
    )
    cit_results, cit_statuses, targets = CitationService.validate_citations(
        tenant_id=verified_tenant,
        authorized_kb_ids=auth_kbs,
        generated_answer=req.generated_answer,
        claims=claims,
        citation_refs=req.citations,
        evidence_by_chunk=state["evidence_by_chunk"],
        document_metadata_map=state["document_metadata_map"],
        db_session=state.get("db_session"),
    )
    history = list(state.get("stage_history") or [])
    history.extend(["claim_extraction", "claim_classification", "citation_validation"])
    return {
        **state,
        "claims": claims,
        "citation_results": cit_results,
        "citation_statuses": cit_statuses,
        "claim_targets": targets,
        "stage_history": history,
    }


def make_verify_claims_node(service: ClaimVerificationService):
    def _node(state: VerificationGraphState) -> VerificationGraphState:
        req = state["request"]
        claim_results = service._verify_claims_batch(
            req=req,
            claims=state["claims"],
            claim_targets=state["claim_targets"],
            cit_statuses=state["citation_statuses"],
            evidence_by_chunk=state["evidence_by_chunk"],
            evidence_hashes=state["evidence_hashes"],
            document_versions=state["document_versions"],
        )

        # Backfill citation claim links
        cit_results = list(state["citation_results"])
        cit_map = {c.citation_id: c for c in cit_results}
        for cr in claim_results:
            for tag in cr.attached_citations:
                item = cit_map.get(tag)
                if item is None:
                    continue
                if cr.verdict in {ClaimVerdict.SUPPORTED, ClaimVerdict.PARTIALLY_SUPPORTED}:
                    if cr.claim_id not in item.supported_claim_ids:
                        item.supported_claim_ids.append(cr.claim_id)
                elif cr.verdict == ClaimVerdict.CONTRADICTED:
                    if cr.claim_id not in item.mismatched_claim_ids:
                        item.mismatched_claim_ids.append(cr.claim_id)
                    item.status = CitationValidationStatus.CONTRADICTORY_CITATION
                    item.is_valid = False
                elif cr.verdict in {ClaimVerdict.UNSUPPORTED, ClaimVerdict.INSUFFICIENT_EVIDENCE}:
                    if cr.claim_id not in item.mismatched_claim_ids:
                        item.mismatched_claim_ids.append(cr.claim_id)
                    if item.is_valid:
                        item.status = CitationValidationStatus.IRRELEVANT_CITATION
                        item.is_valid = False

        conflicts = ConflictDetector.detect(list(state["evidence_by_chunk"].values()))
        all_exceptions = []
        seen = set()
        for cr in claim_results:
            for ex in cr.omitted_exceptions:
                k = (ex.chunk_id, ex.exception_type, ex.condition_text)
                if k not in seen:
                    seen.add(k)
                    all_exceptions.append(ex)

        history = list(state.get("stage_history") or [])
        history.extend(["evidence_alignment", "parallel_verification", "conflict_exception_detection"])
        return {
            **state,
            "claim_results": claim_results,
            "citation_results": cit_results,
            "conflicts": conflicts,
            "exceptions": all_exceptions,
            "stage_history": history,
        }

    return _node


def node_decision_and_report(state: VerificationGraphState) -> VerificationGraphState:
    req = state["request"]
    attempt = int(state.get("attempt", req.regeneration_attempt))
    sec_events = list(state.get("security_events") or [])
    ev_by_chunk = state.get("evidence_by_chunk") or {}

    if sec_events and not ev_by_chunk:
        claims = []
        cit_results = []
        claim_results = []
        conflicts = []
        exceptions = []
    else:
        claims = state.get("claims") or []
        cit_results = state.get("citation_results") or []
        claim_results = state.get("claim_results") or []
        conflicts = state.get("conflicts") or []
        exceptions = state.get("exceptions") or []

    decision = VerificationDecisionEngine.decide(
        claim_results=claim_results,
        citation_results=cit_results,
        conflicts=conflicts,
        exceptions=exceptions,
        security_events=sec_events,
        has_evidence=bool(ev_by_chunk),
        regeneration_count=attempt,
        max_regeneration_attempts=req.verification_config.max_regeneration_attempts,
        strict_mode=req.verification_config.strict_mode,
        require_citations=req.verification_config.require_citations,
        generated_answer=req.generated_answer,
    )

    correction_payload = None
    if decision.needs_correction:
        correction_payload = CorrectionManager.build_correction_request(
            request_id=req.request_id,
            claim_results=claim_results,
            citation_results=cit_results,
            evidence_by_chunk=ev_by_chunk,
            attempt_number=attempt + 1,
        )

    verified_answer = req.generated_answer
    if decision.overall_status == OverallVerificationStatus.BLOCKED:
        verified_answer = "Response blocked due to security or revoked-source policy violation."

    duration_ms = round((time.perf_counter() - float(state.get("start_time", time.perf_counter()))) * 1000, 2)
    history = list(state.get("stage_history") or [])
    history.append("decision_gate")

    report = ReportService.build_report(
        request_id=req.request_id,
        tenant_id=state["verified_tenant_id"],
        knowledge_base_id=req.knowledge_base_id,
        trace_id=state["trace_id"],
        verified_answer=verified_answer,
        regeneration_count=attempt,
        decision=decision,
        claim_results=claim_results,
        citation_results=cit_results,
        conflicts=conflicts,
        exceptions=exceptions,
        correction_payload=correction_payload,
        security_events=sec_events,
        audit_trail=[
            {"stages_executed": history},
            {
                "overall_status": decision.overall_status.value,
                "next_action": decision.next_action.value,
                "attempt": attempt,
            },
        ],
        metrics={
            "duration_ms": duration_ms,
            "total_claims": len(claim_results),
            "supported_claims": sum(1 for c in claim_results if c.verdict == ClaimVerdict.SUPPORTED),
            "contradicted_claims": sum(1 for c in claim_results if c.verdict == ClaimVerdict.CONTRADICTED),
            "unsupported_claims": sum(1 for c in claim_results if c.verdict == ClaimVerdict.UNSUPPORTED),
            "valid_citations": sum(1 for c in cit_results if c.is_valid),
            "total_citations": len(cit_results),
            "conflicts_detected": len(conflicts),
            "omitted_exceptions": len(exceptions),
        },
    )

    VerificationRepository.save_report_batch(
        db_session=state.get("db_session"),
        report=report,
        duration_ms=duration_ms,
    )

    return {
        **state,
        "decision": decision,
        "correction_payload": correction_payload,
        "report": report,
        "stage_history": history,
    }


def node_apply_regeneration(state: VerificationGraphState) -> VerificationGraphState:
    """Bounded loopback to re-verify regenerated answer if regenerator callback is supplied."""
    req = state["request"]
    report = state["report"]
    regenerator = state.get("regenerator")
    if regenerator is None:
        return state
    revised = regenerator(req, report)
    if not revised or revised.strip() == req.generated_answer.strip():
        return {**state, "regenerator": None}

    next_attempt = int(state.get("attempt", 0)) + 1
    next_req = req.model_copy(
        update={
            "generated_answer": revised,
            "structured_claims": [],
            "regeneration_attempt": next_attempt,
            "idempotency_key": None,
        }
    )
    history = list(state.get("stage_history") or [])
    history.append(f"regeneration_attempt_{next_attempt}")
    return {
        **state,
        "request": next_req,
        "attempt": next_attempt,
        "stage_history": history,
    }
