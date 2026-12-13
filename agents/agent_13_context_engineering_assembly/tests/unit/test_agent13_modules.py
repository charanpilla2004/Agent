"""Unit & Edge-Case Tests for Agent 13 Core Modules."""
import math
import pytest
from pydantic import ValidationError

from agents.agent_13_context_engineering_assembly.app.schemas.input_schema import (
    Agent13AssembleRequest,
    ApprovedEvidenceInput,
)
from agents.agent_13_context_engineering_assembly.app.schemas.output_schema import ContextPackageStatus
from agents.agent_13_context_engineering_assembly.app.services.context_assembly_service import ContextAssemblyService
from agents.agent_13_context_engineering_assembly.app.services.context_compressor import CompressionValidator


def _svc() -> ContextAssemblyService:
    return ContextAssemblyService(persist_to_db=False)


def test_input_schema_validation_rejects_nan_and_empty_ids():
    with pytest.raises(ValidationError):
        ApprovedEvidenceInput(chunk_id="", document_id="D1", tenant_id="T1", text="hi")
    with pytest.raises(ValidationError):
        ApprovedEvidenceInput(chunk_id="C1", document_id="D1", tenant_id="T1", text="hi", relevance_score=float("nan"))
    with pytest.raises(ValidationError):
        Agent13AssembleRequest(request_id="R1", tenant_id="T1", original_query="   ")


def test_empty_and_partial_upstream_status_handling():
    req_empty = Agent13AssembleRequest(
        request_id="REQ-EMPTY",
        tenant_id="T1",
        original_query="What is the payment deadline?",
        approved_evidence=[],
    )
    pkg = _svc().assemble(req_empty, verified_tenant_id="T1")
    assert pkg.status == ContextPackageStatus.INSUFFICIENT_EVIDENCE
    assert pkg.evidence == []

    req_partial = Agent13AssembleRequest(
        request_id="REQ-PART",
        tenant_id="T1",
        original_query="What is the leave policy and bonus policy?",
        evidence_status="PARTIAL_GENERATION",
        approved_evidence=[
            ApprovedEvidenceInput(
                chunk_id="C-P1",
                document_id="DOC-1",
                tenant_id="T1",
                source_filename="handbook.pdf",
                page_start=3,
                section_path="HR > Leave",
                document_version=1,
                text="Employees receive 20 days annual paid leave.",
                relevance_score=0.90,
            )
        ],
    )
    pkg_p = _svc().assemble(req_partial, verified_tenant_id="T1")
    assert pkg_p.status == ContextPackageStatus.READY_FOR_GENERATION
    assert len(pkg_p.evidence) == 1


def test_exact_and_cautious_near_duplicate_deduplication():
    req = Agent13AssembleRequest(
        request_id="REQ-DEDUP",
        tenant_id="T1",
        original_query="What is the payment deadline?",
        approved_evidence=[
            ApprovedEvidenceInput(
                chunk_id="C1",
                document_id="DOC-A",
                document_version=1,
                tenant_id="T1",
                source_filename="policy_a.pdf",
                page_start=2,
                section_path="Finance",
                text="Standard vendor invoices must be paid within 30 days of invoice receipt.",
                relevance_score=0.88,
            ),
            # Exact content duplicate from another doc -> consolidate citations!
            ApprovedEvidenceInput(
                chunk_id="C2",
                document_id="DOC-B",
                document_version=1,
                tenant_id="T1",
                source_filename="policy_b.pdf",
                page_start=5,
                section_path="Procurement",
                text="Standard vendor invoices must be paid within 30 days of invoice receipt.",
                relevance_score=0.85,
            ),
            # Similar wording BUT DIFFERENT NUMBER (45 days vs 30 days) -> MUST NOT merge!
            ApprovedEvidenceInput(
                chunk_id="C3",
                document_id="DOC-C",
                document_version=1,
                tenant_id="T1",
                source_filename="policy_c.pdf",
                page_start=7,
                section_path="Enterprise",
                text="Standard vendor invoices must be paid within 45 days of invoice receipt.",
                relevance_score=0.86,
            ),
        ],
    )
    pkg = _svc().assemble(req, verified_tenant_id="T1")
    assert pkg.context_statistics.deduplicated_count >= 1
    assert len(pkg.evidence) == 2
    assert len(pkg.conflicts) == 1
    assert pkg.conflicts[0].resolution_status == "UNRESOLVED"
    # Multi-doc provenance preserved on C1
    c1_item = [e for e in pkg.evidence if e.chunk_id == "C1"][0]
    assert len(c1_item.citations) == 2


def test_exception_preservation_and_mmr_protection():
    req = Agent13AssembleRequest(
        request_id="REQ-EXC",
        tenant_id="T1",
        original_query="What is the leave approval requirement?",
        approved_evidence=[
            ApprovedEvidenceInput(
                chunk_id="C-RULE",
                document_id="D1",
                tenant_id="T1",
                source_filename="hr.pdf",
                page_start=1,
                section_path="Leave",
                document_version=1,
                text="Employees must submit leave requests 14 days in advance.",
                relevance_score=0.92,
            ),
            ApprovedEvidenceInput(
                chunk_id="C-EXC",
                document_id="D1",
                tenant_id="T1",
                source_filename="hr.pdf",
                page_start=1,
                section_path="Leave",
                document_version=1,
                text="Except in the case of emergency leave, prior 14 days notice does not apply subject to manager confirmation.",
                relevance_score=0.45,
            ),
        ],
    )
    pkg = _svc().assemble(req, verified_tenant_id="T1")
    assert len(pkg.exception_relationships) >= 1
    exc_item = [e for e in pkg.evidence if e.chunk_id == "C-EXC"][0]
    assert exc_item.is_protected is True
    assert pkg.validation.exception_preservation_validated is True


def test_token_budget_overflow_and_compression_validator_fallback():
    # Compression validator catches dropped numbers/negations
    ok, reason = CompressionValidator.validate(
        original_text="Annual leave is 20 days. Probation staff are not eligible.",
        compressed_text="Annual leave is 20 days.",
    )
    assert ok is False
    assert "negation" in reason

    # Tiny context window triggers compression on multi-sentence text, preserving rules
    long_text = (
        "Section 4 governs travel reimbursement for employees. "
        "Reimbursement limit is USD 250 per day for hotel lodging. "
        "Standard meals are covered up to USD 75 daily. "
        "Except for pre-approved executive travel, luxury upgrades are not permitted. "
        "Receipts must be submitted within 14 days of trip completion."
    )
    req_comp = Agent13AssembleRequest(
        request_id="REQ-COMP",
        tenant_id="T1",
        original_query="What is the daily hotel lodging reimbursement limit and exception?",
        context_window=220,
        system_prompt="System prompt placeholder",
        output_reserve=40,
        approved_evidence=[
            ApprovedEvidenceInput(
                chunk_id="C-LONG",
                document_id="D-TRV",
                tenant_id="T1",
                source_filename="travel.pdf",
                page_start=3,
                section_path="Travel",
                document_version=1,
                text=long_text,
                relevance_score=0.90,
            )
        ],
    )
    pkg = _svc().assemble(req_comp, verified_tenant_id="T1")
    assert pkg.status in (ContextPackageStatus.READY_FOR_GENERATION, ContextPackageStatus.READY_WITH_WARNINGS)
    assert "250" in pkg.evidence[0].text
    assert "not" in pkg.evidence[0].text.lower()

    # Extreme impossible budget triggers CONTEXT_OVERFLOW honestly instead of silent truncation
    req_ovf = Agent13AssembleRequest(
        request_id="REQ-OVF",
        tenant_id="T1",
        original_query="What is the policy?",
        context_window=128,
        system_prompt="System instruction token overhead " * 40,
        output_reserve=40,
        approved_evidence=[
            ApprovedEvidenceInput(
                chunk_id="C-BIG",
                document_id="D-1",
                tenant_id="T1",
                text=" ".join(f"Clause {i} requires compliance signoff within {i} days." for i in range(1, 20)),
                relevance_score=0.90,
            )
        ],
    )
    pkg_ovf = _svc().assemble(req_ovf, verified_tenant_id="T1")
    assert pkg_ovf.status == ContextPackageStatus.CONTEXT_OVERFLOW


def test_propositions_and_incomplete_citations_not_fabricated():
    req = Agent13AssembleRequest(
        request_id="REQ-PROP",
        tenant_id="T1",
        original_query="What are the annual leave eligibility and days?",
        approved_evidence=[
            ApprovedEvidenceInput(
                chunk_id="C-PROP",
                document_id="D-NO-PAGE",
                tenant_id="T1",
                # Intentionally missing source_filename, page_start, document_version
                text="Employees become eligible for annual leave after six months of continuous service and receive 20 days annually.",
                relevance_score=0.89,
            )
        ],
    )
    pkg = _svc().assemble(req, verified_tenant_id="T1")
    assert len(pkg.propositions) >= 2
    cit = pkg.evidence[0].citations[0]
    # Must NOT invent fake page numbers or filenames
    assert cit.page_start is None
    assert cit.source_filename is None
    assert cit.citation_complete is False
    assert "page_start" in cit.missing_citation_fields
