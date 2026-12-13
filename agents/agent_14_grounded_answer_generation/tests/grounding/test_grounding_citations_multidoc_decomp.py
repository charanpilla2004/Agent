"""Grounding, Numerical, Entailment, Citation, Multi-Document & Decomposition Tests."""
import asyncio

from agents.agent_14_grounded_answer_generation.app.models.claim_models import ClaimGroundingStatus
from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextConflictInput,
    ContextEvidenceItemInput,
    DecomposedSubQuestionInput,
    GenerationConfigInput,
)
from agents.agent_14_grounded_answer_generation.app.models.response_models import GenerationStatus
from agents.agent_14_grounded_answer_generation.app.providers.provider_factory import ProviderFactory
from agents.agent_14_grounded_answer_generation.app.services.generation_service import (
    GroundedGenerationService,
)
from agents.agent_14_grounded_answer_generation.tests.conftest import MockAsyncProvider


def _run_with_mock(req: Agent14GenerateRequest, mock_payload: dict):
    factory = ProviderFactory()
    factory.register_provider("gemini", MockAsyncProvider(name="gemini", handler=lambda _m, _c: mock_payload))
    svc = GroundedGenerationService(factory=factory, persist_to_db=False)
    return asyncio.run(svc.generate(req, verified_tenant_id=req.tenant_id))


def test_supported_claim_and_citation_validation():
    req = Agent14GenerateRequest(
        request_id="REQ-G1",
        tenant_id="T-G",
        original_query="What is the maternity leave duration?",
        context_package_id="CTX-G1",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="C101",
                document_id="DOC-HR",
                document_name="hr_handbook.pdf",
                page=12,
                document_version=3,
                tenant_id="T-G",
                text="Permanent employees receive 26 weeks of paid maternity leave.",
            )
        ],
        generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"]),
    )
    resp = _run_with_mock(
        req,
        {
            "answer": "Permanent employees receive 26 weeks of paid maternity leave [C101].",
            "status": "ANSWERED",
            "claims": [{"claim_id": "CLM-001", "text": "Permanent employees receive 26 weeks of paid maternity leave.", "citations": ["C101"]}],
            "limitations": [],
        },
    )
    assert resp.status == GenerationStatus.ANSWERED
    assert resp.validation_results.grounding_passed is True
    assert resp.validation_results.citations_passed is True
    assert resp.validation_results.citation_coverage_ratio == 1.0
    assert resp.citations[0].document_name == "hr_handbook.pdf"
    assert resp.citations[0].page == 12


def test_numerical_mismatch_hallucination_and_fake_citation_blocked():
    req = Agent14GenerateRequest(
        request_id="REQ-G2",
        tenant_id="T-G",
        original_query="What is the payment deadline?",
        context_package_id="CTX-G2",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="C1",
                document_id="D1",
                tenant_id="T-G",
                text="Vendor invoices are due within 30 days.",
            ),
            ContextEvidenceItemInput(
                chunk_id="C-CAFETERIA",
                document_id="D2",
                tenant_id="T-G",
                text="Cafeteria lunch hours run from noon until two daily.",
            ),
        ],
        generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"]),
    )
    # 1. Altered number (45 days instead of 30 days) -> NUMERICAL_MISMATCH -> blocked/abstained!
    resp_num = _run_with_mock(
        req,
        {
            "answer": "Vendor invoices are due within 45 days [C1].",
            "status": "ANSWERED",
            "claims": [{"claim_id": "CLM-001", "text": "Vendor invoices are due within 45 days.", "citations": ["C1"]}],
            "limitations": [],
        },
    )
    assert resp_num.status == GenerationStatus.INSUFFICIENT_EVIDENCE
    assert resp_num.claims[0].grounding_status == ClaimGroundingStatus.NUMERICAL_MISMATCH
    assert resp_num.validation_results.numerical_passed is False

    # 2. Fake citation ID -> rejected
    resp_fake = _run_with_mock(
        req,
        {
            "answer": "Vendor invoices are due within 30 days [CHK-FAKE-999].",
            "status": "ANSWERED",
            "claims": [{"claim_id": "CLM-001", "text": "Vendor invoices are due within 30 days.", "citations": ["CHK-FAKE-999"]}],
            "limitations": [],
        },
    )
    assert resp_fake.status in (GenerationStatus.INSUFFICIENT_EVIDENCE, GenerationStatus.GENERATION_FAILED)
    assert resp_fake.validation_results.safety_passed is False

    # 3. Wrong chunk citation (attached cafeteria chunk to invoice claim) -> unentailed!
    resp_wrong = _run_with_mock(
        req,
        {
            "answer": "Vendor invoices are due within 30 days [C-CAFETERIA].",
            "status": "ANSWERED",
            "claims": [{"claim_id": "CLM-001", "text": "Vendor invoices are due within 30 days.", "citations": ["C-CAFETERIA"]}],
            "limitations": [],
        },
    )
    assert resp_wrong.status == GenerationStatus.INSUFFICIENT_EVIDENCE


def test_multidoc_conflict_and_decomposed_partial_coverage():
    req_conf = Agent14GenerateRequest(
        request_id="REQ-MD-1",
        tenant_id="T-G",
        original_query="What is the notice period?",
        context_package_id="CTX-MD1",
        evidence=[
            ContextEvidenceItemInput(chunk_id="C1", document_id="D-2024", document_version=1, tenant_id="T-G", text="Employee notice period is 30 days under Policy D-2024."),
            ContextEvidenceItemInput(chunk_id="C2", document_id="D-2025", document_version=2, tenant_id="T-G", text="Employee notice period is 60 days under Policy D-2025."),
        ],
        conflicts=[
            ContextConflictInput(
                conflict_id="CONF-1",
                topic_key="notice_period",
                evidence_ids=["C1", "C2"],
                document_ids=["D-2024", "D-2025"],
                conflicting_values=["30 days", "60 days"],
                resolution_status="UNRESOLVED",
                explanation="Policy D-2024 specifies 30 days whereas Policy D-2025 specifies 60 days.",
            )
        ],
        generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"]),
    )
    resp_conf = _run_with_mock(
        req_conf,
        {
            "answer": "There is a conflict between documents: Policy D-2024 states 30 days [C1], whereas Policy D-2025 states 60 days [C2].",
            "status": "CONFLICTED",
            "claims": [
                {"claim_id": "CLM-001", "text": "Policy D-2024 states employee notice period is 30 days.", "citations": ["C1"]},
                {"claim_id": "CLM-002", "text": "Policy D-2025 states employee notice period is 60 days.", "citations": ["C2"]},
            ],
            "limitations": ["Unresolved conflict between D-2024 and D-2025."],
        },
    )
    assert resp_conf.status == GenerationStatus.CONFLICTED
    assert resp_conf.validation_results.consistency_passed is True

    # Decomposed query: 1 supported sub-question + 1 missing -> MUST NOT report ANSWERED
    req_dec = Agent14GenerateRequest(
        request_id="REQ-DEC-1",
        tenant_id="T-G",
        original_query="What is the leave policy and stock option vesting schedule?",
        context_package_id="CTX-DEC1",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="C-L",
                document_id="D-HR",
                tenant_id="T-G",
                text="Annual leave entitlement is 20 days per year.",
                supported_components=["SQ-1"],
            )
        ],
        sub_questions=[
            DecomposedSubQuestionInput(subquestion_id="SQ-1", question_text="What is the leave policy?", assigned_chunk_ids=["C-L"]),
            DecomposedSubQuestionInput(subquestion_id="SQ-2", question_text="What is stock vesting?", assigned_chunk_ids=[]),
        ],
        generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"]),
    )
    resp_dec = _run_with_mock(
        req_dec,
        {
            "answer": "Annual leave entitlement is 20 days per year [C-L]. Stock vesting details are not available.",
            "status": "PARTIALLY_ANSWERED",
            "claims": [{"claim_id": "CLM-001", "text": "Annual leave entitlement is 20 days per year.", "citations": ["C-L"]}],
            "sub_question_answers": [
                {"subquestion_id": "SQ-1", "question_text": "What is the leave policy?", "answer": "20 days per year [C-L]", "citations": ["C-L"], "status": "ANSWERED"},
                {"subquestion_id": "SQ-2", "question_text": "What is stock vesting?", "answer": "Not found in documents.", "citations": [], "status": "INSUFFICIENT"},
            ],
            "limitations": ["SQ-2 lacks supporting evidence."],
        },
    )
    assert resp_dec.status == GenerationStatus.PARTIALLY_ANSWERED
