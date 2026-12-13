"""Adversarial & Edge-Case Verification Tests: Negations, Abstentions, Missing Citations & Collisions."""
import pytest
from pydantic import ValidationError

from agents.agent_15_claim_verification.app.api.schemas.request import (
    Agent15VerifyRequest,
    CitationRefInput,
    EvidenceChunkInput,
    VerificationConfigInput,
)
from agents.agent_15_claim_verification.app.models.enums import (
    ClaimVerdict,
    OverallVerificationStatus,
    VerificationNextAction,
)
from agents.agent_15_claim_verification.app.services.verification_service import ClaimVerificationService


def test_negation_reversal_caught():
    svc = ClaimVerificationService()
    req = Agent15VerifyRequest(
        request_id="REQ-ADV-1",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-HR",
        query="Are interns eligible for overtime?",
        generated_answer="Interns are eligible for paid overtime. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1")],
        evidence=[
            EvidenceChunkInput(
                chunk_id="CHK-1",
                document_id="DOC-1",
                text="Interns are not eligible for paid overtime under company policy.",
                tenant_id="TENANT-A",
                knowledge_base_id="KB-HR",
            )
        ],
    )
    rep = svc.verify_once(req=req, verified_tenant_id="TENANT-A")
    assert rep.claim_results[0].verdict == ClaimVerdict.CONTRADICTED
    assert rep.overall_status == OverallVerificationStatus.NEEDS_CORRECTION


def test_empty_evidence_abstention_vs_fabricated_claim():
    svc = ClaimVerificationService()
    # Clean abstention -> ABSTAIN + INSUFFICIENT_EVIDENCE
    req_abs = Agent15VerifyRequest(
        request_id="REQ-ADV-2A",
        tenant_id="TENANT-A",
        query="What is the Martian holiday policy?",
        generated_answer="I do not have sufficient information in the company documents to answer this.",
        evidence=[],
    )
    rep_abs = svc.verify_once(req=req_abs, verified_tenant_id="TENANT-A")
    assert rep_abs.overall_status == OverallVerificationStatus.INSUFFICIENT_EVIDENCE
    assert rep_abs.next_action == VerificationNextAction.ABSTAIN

    # Confident claim with empty evidence -> REQUEST_ADDITIONAL_RETRIEVAL
    req_fab = Agent15VerifyRequest(
        request_id="REQ-ADV-2B",
        tenant_id="TENANT-A",
        query="What is the Martian holiday policy?",
        generated_answer="Employees receive 50 days of Martian holiday pay.",
        evidence=[],
    )
    rep_fab = svc.verify_once(req=req_fab, verified_tenant_id="TENANT-A")
    assert rep_fab.overall_status == OverallVerificationStatus.INSUFFICIENT_EVIDENCE
    assert rep_fab.next_action == VerificationNextAction.REQUEST_ADDITIONAL_RETRIEVAL


def test_missing_citation_under_strict_mode_rejected():
    svc = ClaimVerificationService()
    req = Agent15VerifyRequest(
        request_id="REQ-ADV-3",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-HR",
        query="Sick leave?",
        generated_answer="Employees receive 10 sick days per year.",
        citations=[],
        evidence=[
            EvidenceChunkInput(
                chunk_id="CHK-1",
                document_id="DOC-1",
                text="Employees receive 10 sick days per year.",
                tenant_id="TENANT-A",
                knowledge_base_id="KB-HR",
            )
        ],
        verification_config=VerificationConfigInput(strict_mode=True, require_citations=True),
    )
    rep = svc.verify_once(req=req, verified_tenant_id="TENANT-A")
    assert rep.overall_status == OverallVerificationStatus.NEEDS_CORRECTION


def test_schema_rejects_oversized_answer_and_extra_fields():
    with pytest.raises(ValidationError):
        Agent15VerifyRequest(
            request_id="REQ-ADV-4",
            tenant_id="TENANT-A",
            query="Test",
            generated_answer="x" * 40000,
        )

    with pytest.raises(ValidationError):
        Agent15VerifyRequest(
            request_id="REQ-ADV-5",
            tenant_id="TENANT-A",
            query="Test",
            generated_answer="Ok",
            unexpected_attacker_field="bad",
        )
