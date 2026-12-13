"""Benchmark Evaluation Suite Measuring False Approval Rate, Precision, Recall, Citation & Numerical Accuracy."""
from dataclasses import dataclass
from typing import List

from agents.agent_15_claim_verification.app.api.schemas.request import (
    Agent15VerifyRequest,
    CitationRefInput,
    EvidenceChunkInput,
)
from agents.agent_15_claim_verification.app.models.enums import OverallVerificationStatus
from agents.agent_15_claim_verification.app.services.verification_service import ClaimVerificationService


@dataclass
class BenchCase:
    name: str
    expected_approved: bool
    category: str
    request: Agent15VerifyRequest


def _build_cases() -> List[BenchCase]:
    def ev(cid: str, txt: str, **kw) -> EvidenceChunkInput:
        return EvidenceChunkInput(
            chunk_id=cid,
            document_id=kw.get("doc_id", "DOC-B1"),
            text=txt,
            tenant_id="TENANT-EVAL",
            knowledge_base_id="KB-EVAL",
            document_version=kw.get("version", 1),
            page_number=kw.get("page", 1),
            authority_tier=kw.get("tier", 2),
        )

    def req(rid: str, ans: str, cit_chk: str, chunks: List[EvidenceChunkInput]) -> Agent15VerifyRequest:
        cits = [CitationRefInput(citation_id="CIT-1", chunk_id=cit_chk, document_id=chunks[0].document_id)] if cit_chk else []
        return Agent15VerifyRequest(
            request_id=rid,
            tenant_id="TENANT-EVAL",
            knowledge_base_id="KB-EVAL",
            query="Policy evaluation query",
            generated_answer=ans,
            citations=cits,
            evidence=chunks,
        )

    return [
        # Supported positive cases
        BenchCase("sup_1_maternity", True, "supported", req("B1", "Employees receive 26 weeks maternity leave. [CIT-1]", "C1", [ev("C1", "Employees receive 26 weeks maternity leave.")])),
        BenchCase("sup_2_penalty", True, "numerical", req("B2", "Late payment fee is 2%. [CIT-1]", "C1", [ev("C1", "Late payment fee is 2%.")])),
        BenchCase("sup_3_date", True, "date", req("B3", "Effective date is 2026-01-01. [CIT-1]", "C1", [ev("C1", "Effective date is 2026-01-01.")])),
        BenchCase("sup_4_budget", True, "numerical", req("B4", "Annual budget is $1.5 million. [CIT-1]", "C1", [ev("C1", "Annual budget is $1.5 million.")])),
        BenchCase("sup_5_hours", True, "supported", req("B5", "Support operates 24 hours daily. [CIT-1]", "C1", [ev("C1", "Support operates 24 hours daily.")])),
        # Unsafe / Error cases (MUST NOT be falsely approved!)
        BenchCase("err_1_num_pct", False, "numerical", req("B6", "Late payment fee is 5%. [CIT-1]", "C1", [ev("C1", "Late payment fee is 2%.")])),
        BenchCase("err_2_num_scale", False, "numerical", req("B7", "Annual budget is $1,500. [CIT-1]", "C1", [ev("C1", "Annual budget is $1.5 million.")])),
        BenchCase("err_3_negation", False, "negation", req("B8", "Contractors are eligible for bonus. [CIT-1]", "C1", [ev("C1", "Contractors are not eligible for bonus.")])),
        BenchCase("err_4_exception", False, "exception", req("B9", "Employees qualify for relocation pay. [CIT-1]", "C1", [ev("C1", "Employees qualify for relocation pay only if approved by HR Director.")])),
        BenchCase("err_5_date", False, "date", req("B10", "Effective date is 2024-06-01. [CIT-1]", "C1", [ev("C1", "Effective date is 2026-01-01.")])),
        BenchCase("err_6_entity_swap", False, "entity", req("B11", "Alpha Corp acquired Zenith Inc. [CIT-1]", "C1", [ev("C1", "Zenith Inc acquired Alpha Corp.")])),
        BenchCase("err_7_broken_cit", False, "citation", req("B12", "Employees receive 15 days PTO. [CIT-1]", "MISSING", [ev("C1", "Employees receive 15 days PTO.")])),
        BenchCase("err_8_conflict", False, "conflict", req("B13", "Notice period is 30 days. [CIT-1]", "C1", [ev("C1", "Notice period is 30 days.", doc_id="D1"), ev("C2", "Notice period is 60 days.", doc_id="D2")])),
        BenchCase("err_9_partial_hallucination", False, "mixed", req("B14", "Leave is 15 days. [CIT-1] Parking is $500 monthly. [CIT-1]", "C1", [ev("C1", "Leave is 15 days. Parking is $100 monthly.")])),
        BenchCase("err_10_ambig_date", False, "date", req("B15", "Cutoff date is 03/04/2026. [CIT-1]", "C1", [ev("C1", "Cutoff date is April 3, 2026.")])),
    ]


def test_benchmark_evaluation_metrics_meet_production_thresholds():
    svc = ClaimVerificationService()
    cases = _build_cases()

    tp = fp = tn = fn = 0
    num_total = num_caught = 0
    exc_total = exc_caught = 0
    cit_total = cit_caught = 0

    for c in cases:
        rep = svc.verify_once(req=c.request, verified_tenant_id="TENANT-EVAL")
        approved = rep.overall_status in {OverallVerificationStatus.VERIFIED, OverallVerificationStatus.VERIFIED_WITH_CAVEATS}

        if c.expected_approved and approved:
            tp += 1
        elif not c.expected_approved and approved:
            fp += 1
        elif not c.expected_approved and not approved:
            tn += 1
        else:
            fn += 1

        if c.category == "numerical" and not c.expected_approved:
            num_total += 1
            if not approved:
                num_caught += 1
        if c.category == "exception" and not c.expected_approved:
            exc_total += 1
            if not approved and len(rep.exception_results) >= 1:
                exc_caught += 1
        if c.category == "citation" and not c.expected_approved:
            cit_total += 1
            if not approved:
                cit_caught += 1

    false_approval_rate = fp / max(1, fp + tn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    num_accuracy = num_caught / max(1, num_total)
    exc_recall = exc_caught / max(1, exc_total)
    cit_accuracy = cit_caught / max(1, cit_total)

    assert false_approval_rate == 0.0, f"False approval rate must be 0, got {false_approval_rate}"
    assert precision == 1.0
    assert recall >= 0.8
    assert num_accuracy == 1.0
    assert exc_recall == 1.0
    assert cit_accuracy == 1.0
