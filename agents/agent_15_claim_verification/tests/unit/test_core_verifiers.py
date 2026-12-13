"""Unit Tests Covering Core Verifiers: Numerical, Date, Entity, Exception, Conflict, Decision & Corrections."""
import pytest

from agents.agent_15_claim_verification.app.api.schemas.request import (
    Agent15VerifyRequest,
    CitationRefInput,
    EvidenceChunkInput,
    VerificationConfigInput,
)
from agents.agent_15_claim_verification.app.models.enums import (
    CitationValidationStatus,
    ClaimVerdict,
    OverallVerificationStatus,
    VerificationNextAction,
)
from agents.agent_15_claim_verification.app.services.verification_service import ClaimVerificationService


def _svc() -> ClaimVerificationService:
    return ClaimVerificationService()


def _ev(
    chunk_id: str,
    text: str,
    doc_id: str = "DOC-1",
    tenant_id: str = "TENANT-A",
    kb_id: str = "KB-HR",
    version: int = 1,
    page: int = 1,
    is_revoked: bool = False,
    authority_tier: int = 2,
    effective_date: str | None = None,
) -> EvidenceChunkInput:
    return EvidenceChunkInput(
        chunk_id=chunk_id,
        document_id=doc_id,
        text=text,
        tenant_id=tenant_id,
        knowledge_base_id=kb_id,
        document_version=version,
        page_number=page,
        is_revoked=is_revoked,
        authority_tier=authority_tier,
        effective_date=effective_date,
    )


def test_supported_claim_with_valid_citation():
    req = Agent15VerifyRequest(
        request_id="REQ-U1",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-HR",
        query="What is the maternity leave duration?",
        generated_answer="Permanent employees receive 26 weeks of paid maternity leave. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1")],
        evidence=[_ev("CHK-1", "Permanent employees receive 26 weeks of paid maternity leave.")],
    )
    rep = _svc().verify_once(req=req, verified_tenant_id="TENANT-A")
    assert rep.overall_status == OverallVerificationStatus.VERIFIED
    assert rep.next_action == VerificationNextAction.APPROVE_DELIVERY
    assert rep.claim_results[0].verdict == ClaimVerdict.SUPPORTED
    assert rep.citation_results[0].is_valid is True


def test_number_mismatch_percentage_and_financial_scaling():
    # Case 1: Late penalty 5% vs 2%
    req1 = Agent15VerifyRequest(
        request_id="REQ-U2A",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-FIN",
        query="What is the late payment penalty?",
        generated_answer="The late payment penalty is 5%. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1")],
        evidence=[_ev("CHK-1", "The late payment penalty is 2%.", kb_id="KB-FIN")],
    )
    rep1 = _svc().verify_once(req=req1, verified_tenant_id="TENANT-A")
    assert rep1.overall_status == OverallVerificationStatus.NEEDS_CORRECTION
    assert rep1.claim_results[0].verdict == ClaimVerdict.CONTRADICTED
    assert rep1.claim_results[0].numerical_check.passed is False

    # Case 2: $5,000 vs $5 million scaling error
    req2 = Agent15VerifyRequest(
        request_id="REQ-U2B",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-FIN",
        query="What was Q3 revenue?",
        generated_answer="Q3 revenue reached $5,000. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1")],
        evidence=[_ev("CHK-1", "Q3 revenue reached $5 million.", kb_id="KB-FIN")],
    )
    rep2 = _svc().verify_once(req=req2, verified_tenant_id="TENANT-A")
    assert rep2.claim_results[0].verdict == ClaimVerdict.CONTRADICTED
    assert rep2.overall_status == OverallVerificationStatus.NEEDS_CORRECTION


def test_derived_arithmetic_verification():
    # Sum 120 + 80 = 200 should pass as derivable from cited chunks
    req = Agent15VerifyRequest(
        request_id="REQ-U3",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-FIN",
        query="What was total revenue across regions?",
        generated_answer="Total combined revenue across North and South regions is $200 million. [CIT-1] [CIT-2]",
        citations=[
            CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1"),
            CitationRefInput(citation_id="CIT-2", chunk_id="CHK-2", document_id="DOC-2"),
        ],
        evidence=[
            _ev("CHK-1", "North region revenue is $120 million.", doc_id="DOC-1", kb_id="KB-FIN"),
            _ev("CHK-2", "South region revenue is $80 million.", doc_id="DOC-2", kb_id="KB-FIN"),
        ],
    )
    rep = _svc().verify_once(req=req, verified_tenant_id="TENANT-A")
    assert rep.claim_results[0].numerical_check.passed is True


def test_date_mismatch_and_ambiguous_slash_date():
    # Mismatch
    req1 = Agent15VerifyRequest(
        request_id="REQ-U4A",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-HR",
        query="When does the policy take effect?",
        generated_answer="The policy takes effect on 2025-07-01. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1")],
        evidence=[_ev("CHK-1", "The policy takes effect on 2026-01-01.")],
    )
    rep1 = _svc().verify_once(req=req1, verified_tenant_id="TENANT-A")
    assert rep1.claim_results[0].verdict == ClaimVerdict.CONTRADICTED
    assert rep1.claim_results[0].date_check.passed is False

    # Ambiguous date 04/05/2026
    req2 = Agent15VerifyRequest(
        request_id="REQ-U4B",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-HR",
        query="When does open enrollment start?",
        generated_answer="Open enrollment begins on 04/05/2026. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1")],
        evidence=[_ev("CHK-1", "Open enrollment begins on May 4, 2026.")],
    )
    rep2 = _svc().verify_once(req=req2, verified_tenant_id="TENANT-A")
    assert rep2.claim_results[0].date_check.passed is False
    assert rep2.claim_results[0].date_check.ambiguous_dates == ["04/05/2026"]


def test_entity_relationship_reversal():
    req = Agent15VerifyRequest(
        request_id="REQ-U5",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-LEG",
        query="Who acquired Acme Corp?",
        generated_answer="Acme Corp acquired Beta Labs in 2025. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1")],
        evidence=[_ev("CHK-1", "Beta Labs acquired Acme Corp in 2025.", kb_id="KB-LEG")],
    )
    rep = _svc().verify_once(req=req, verified_tenant_id="TENANT-A")
    assert rep.claim_results[0].entity_check.relationship_mismatch is True
    assert rep.claim_results[0].verdict == ClaimVerdict.CONTRADICTED


def test_omitted_critical_exception_triggers_correction():
    req = Agent15VerifyRequest(
        request_id="REQ-U6",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-HR",
        query="Are employees eligible for tuition reimbursement?",
        generated_answer="Employees are eligible for tuition reimbursement. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1")],
        evidence=[_ev("CHK-1", "Employees are eligible for tuition reimbursement only if they have at least 1 year of service and manager approval.")],
    )
    rep = _svc().verify_once(req=req, verified_tenant_id="TENANT-A")
    assert len(rep.exception_results) >= 1
    assert rep.overall_status == OverallVerificationStatus.NEEDS_CORRECTION
    assert rep.correction_instructions is not None
    assert "ADD_OMITTED_CONDITIONS" in rep.correction_instructions.failed_claims[0].required_action


def test_conflicting_evidence_detected_and_not_silently_approved():
    req = Agent15VerifyRequest(
        request_id="REQ-U7",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-HR",
        query="How many annual PTO days do employees get?",
        generated_answer="Employees receive 20 PTO days per year. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1")],
        evidence=[
            _ev("CHK-1", "Employees receive 20 PTO days per year.", doc_id="DOC-1", authority_tier=2, effective_date="2025-01-01"),
            _ev("CHK-2", "Employees receive 15 PTO days per year.", doc_id="DOC-2", authority_tier=2, effective_date="2025-01-01"),
        ],
    )
    rep = _svc().verify_once(req=req, verified_tenant_id="TENANT-A")
    assert len(rep.conflicts) >= 1
    assert rep.overall_status == OverallVerificationStatus.CONFLICTING_EVIDENCE


def test_partial_critical_failure_not_averaged_away():
    req = Agent15VerifyRequest(
        request_id="REQ-U8",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-HR",
        query="Summarize leave benefits.",
        generated_answer=(
            "Full-time staff get 12 sick days per year. [CIT-1] "
            "New hires receive $10,000 in wellness stipends. [CIT-1] "
            "Employees receive 10 public holidays per year. [CIT-1]"
        ),
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1")],
        evidence=[_ev("CHK-1", "Full-time staff get 12 sick days per year and 10 public holidays per year. Wellness stipend is $500.")],
    )
    rep = _svc().verify_once(req=req, verified_tenant_id="TENANT-A")
    assert rep.overall_status == OverallVerificationStatus.NEEDS_CORRECTION
    assert rep.confidence < 0.5


def test_citation_failure_modes():
    # Fabricated / Broken citation
    req_broken = Agent15VerifyRequest(
        request_id="REQ-U9A",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-HR",
        query="Sick leave?",
        generated_answer="Staff get 12 sick days. [CIT-999]",
        citations=[CitationRefInput(citation_id="CIT-999", chunk_id="MISSING-CHK", document_id="DOC-99")],
        evidence=[_ev("CHK-1", "Staff get 12 sick days.")],
    )
    rep_b = _svc().verify_once(req=req_broken, verified_tenant_id="TENANT-A")
    assert rep_b.citation_results[0].status == CitationValidationStatus.BROKEN_REFERENCE

    # Version mismatch
    req_ver = Agent15VerifyRequest(
        request_id="REQ-U9B",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-HR",
        query="Sick leave?",
        generated_answer="Staff get 12 sick days. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1", document_version=1)],
        evidence=[_ev("CHK-1", "Staff get 12 sick days.", version=3)],
    )
    rep_v = _svc().verify_once(req=req_ver, verified_tenant_id="TENANT-A")
    assert rep_v.citation_results[0].status == CitationValidationStatus.VERSION_MISMATCH
    assert rep_v.overall_status == OverallVerificationStatus.NEEDS_CORRECTION

    # Location mismatch
    req_loc = Agent15VerifyRequest(
        request_id="REQ-U9C",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-HR",
        query="Sick leave?",
        generated_answer="Staff get 12 sick days. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1", page_number=99)],
        evidence=[_ev("CHK-1", "Staff get 12 sick days.", page=2)],
    )
    rep_l = _svc().verify_once(req=req_loc, verified_tenant_id="TENANT-A")
    assert rep_l.citation_results[0].status == CitationValidationStatus.LOCATION_MISMATCH
