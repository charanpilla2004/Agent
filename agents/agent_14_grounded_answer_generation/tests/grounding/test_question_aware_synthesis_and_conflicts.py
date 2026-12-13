"""Regression tests for question-aware RAG synthesis, conflict hygiene, and Agent 12-15 integration."""
import asyncio

from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    ConflictGroupRecord,
    WorkingEvidence,
)
from agents.agent_13_context_engineering_assembly.app.services.conflict_detector import ContextConflictDetector
from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
    GenerationConfigInput,
)
from agents.agent_14_grounded_answer_generation.app.prompts.prompt_builder import PromptMessageBuilder
from agents.agent_14_grounded_answer_generation.app.prompts.templates import classify_question_style
from agents.agent_14_grounded_answer_generation.app.providers.base import (
    BaseLLMProvider,
    ModelCapabilities,
    NormalizedProviderResponse,
    NormalizedTokenUsage,
    ProviderMessage,
)
from agents.agent_14_grounded_answer_generation.app.providers.provider_factory import ProviderFactory
from agents.agent_14_grounded_answer_generation.app.services.generation_service import GroundedGenerationService
from agents.agent_15_claim_verification.app.api.schemas.request import Agent15VerifyRequest, CitationRefInput, EvidenceChunkInput
from agents.agent_15_claim_verification.app.core.conflict_detector import ConflictDetector as Agent15ConflictDetector
from agents.agent_15_claim_verification.app.core.entity_verifier import EntityVerifier
from agents.agent_15_claim_verification.app.services.verification_service import ClaimVerificationService


class _CapturingMockLLMProvider(BaseLLMProvider):
    provider_name = "gemini"

    def __init__(self, json_reply: str) -> None:
        self.json_reply = json_reply
        self.captured_messages: list[ProviderMessage] = []

    def get_model_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(provider="gemini", model=model, context_window=32768, max_output_tokens=2048)

    async def generate(self, *, messages, model, request_id, temperature=0.1, top_p=None, max_output_tokens=1024, stop_sequences=None, timeout_seconds=25.0):
        return await self.generate_structured(
            messages=messages,
            model=model,
            json_schema={},
            request_id=request_id,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )

    async def stream(self, *, messages, model, request_id, temperature=0.1, top_p=None, max_output_tokens=1024, timeout_seconds=25.0):
        yield self.json_reply

    async def health_check(self) -> bool:
        return True

    async def generate_structured(self, *, messages, model, json_schema, request_id, temperature=0.1, top_p=None, max_output_tokens=1024, timeout_seconds=25.0):
        self.captured_messages = list(messages)
        return NormalizedProviderResponse(
            provider="gemini",
            model=model,
            generated_content=self.json_reply,
            request_id=request_id,
            token_usage=NormalizedTokenUsage(input_tokens=120, output_tokens=45, total_tokens=165),
            finish_reason="stop",
            latency_ms=12.5,
        )


def test_question_style_classification_and_prompt_separation() -> None:
    assert classify_question_style("Describe the Meeting Intelligence project.") == "describe"
    assert classify_question_style("Which technologies were used in Meeting Intelligence?") == "list"
    assert classify_question_style("Summarize all available information about the internship.") == "summarize"
    assert classify_question_style("What information is available about internship completion?") == "when_who_where"
    assert classify_question_style("Compare 2025 and 2026 leave policies.") == "compare"

    req = Agent14GenerateRequest(
        request_id="REQ-PR-1",
        tenant_id="tenant_a",
        original_query="Describe the Meeting Intelligence project.",
        context_package_id="CTX-PR-1",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="chk_proj_1",
                document_id="doc_resume",
                document_name="Resume.pdf",
                tenant_id="tenant_a",
                text="Meeting Intelligence | React.js| Node.js| MySQL| Designed and developed an executive platform to automate multi-speaker meeting transcription.",
            )
        ],
    )
    msgs, _, _ = PromptMessageBuilder.build(request=req, profile="single_document")
    roles = [m.role for m in msgs]
    assert roles[0] == "system"
    assert "Do NOT copy entire retrieved chunks" in msgs[0].content
    assert any(m.role == "developer" and "QUESTION_TYPE (describe)" in m.content for m in msgs)
    assert any("<<<UNTRUSTED_EVIDENCE_START>>>" in m.content for m in msgs)
    assert msgs[-2].role == "user" and msgs[-2].content.startswith("ORIGINAL_USER_QUERY:")


def test_llm_invocation_returns_synthesized_answer_not_raw_chunk() -> None:
    factory = ProviderFactory()
    mock_prov = _CapturingMockLLMProvider(
        '{"answer": "Meeting Intelligence is an executive platform built with React.js, Node.js, and MySQL to automate multi-speaker meeting transcription.", '
        '"status": "ANSWERED", '
        '"claims": [{"claim_id": "CLM-001", "text": "Meeting Intelligence is an executive platform built with React.js, Node.js, and MySQL to automate multi-speaker meeting transcription.", "citations": ["chk_proj_1"]}], '
        '"limitations": []}'
    )
    factory.register_provider("gemini", mock_prov)
    svc = GroundedGenerationService(factory=factory, persist_to_db=False)

    req = Agent14GenerateRequest(
        request_id="REQ-LLM-SYN",
        tenant_id="tenant_a",
        original_query="Describe the Meeting Intelligence project.",
        context_package_id="CTX-LLM-SYN",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="chk_proj_1",
                document_id="doc_resume",
                document_name="Resume.pdf",
                tenant_id="tenant_a",
                text="Nov' 2026\nMeeting Intelligence | React.js| Node.js| MySQL|\nDesigned and developed an executive platform to automate multi-speaker meeting transcription.",
            )
        ],
        generation_config=GenerationConfigInput(provider="gemini", allow_extractive_fallback=False),
    )
    resp = asyncio.run(svc.generate(req, verified_tenant_id="tenant_a"))
    assert len(mock_prov.captured_messages) >= 4
    assert resp.status.value == "ANSWERED"
    assert "|" not in resp.answer
    assert "React.js, Node.js, and MySQL" in resp.answer
    assert resp.generation_metadata["extractive_fallback_used"] is False


def test_fallback_synthesizes_clean_question_aware_prose_without_raw_headers() -> None:
    factory = ProviderFactory()

    class _DownProvider(_CapturingMockLLMProvider):
        async def generate_structured(self, **kwargs):
            raise RuntimeError("offline")

    factory.register_provider("gemini", _DownProvider("{}"))
    svc = GroundedGenerationService(factory=factory, persist_to_db=False)

    cert_text = (
        "[Document: Document_a0 | Page: 1]\n"
        "MYBLOCKS Date: Jun 29th INTERNSHIP CERTIFICATE This is to certify that Mr.MG Aboorvan "
        "has successfully completed an Internship with Myblocks for months. "
        "During the internship period, he worked on projects related to Machine Learning, and Fullstack- React."
    )
    req = Agent14GenerateRequest(
        request_id="REQ-FB-CERT",
        tenant_id="tenant_a",
        original_query="What information is available about internship completion?",
        context_package_id="CTX-FB-CERT",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="chk_cert_1",
                document_id="doc_cert",
                document_name="Internship agreement Aboorvan.pdf",
                tenant_id="tenant_a",
                text=cert_text,
            )
        ],
        generation_config=GenerationConfigInput(provider="gemini", allow_extractive_fallback=True, allowed_providers=["gemini"]),
    )
    resp = asyncio.run(svc.generate(req, verified_tenant_id="tenant_a"))
    assert resp.status.value == "ANSWERED"
    assert "INTERNSHIP CERTIFICATE" not in resp.answer
    assert "This is to certify" not in resp.answer
    assert "[Document:" not in resp.answer
    assert "Aboorvan" in resp.answer and "Myblocks" in resp.answer and "Jun 29th" in resp.answer

    tech_req = Agent14GenerateRequest(
        request_id="REQ-FB-TECH",
        tenant_id="tenant_a",
        original_query="Which technologies were used in Meeting Intelligence?",
        context_package_id="CTX-FB-TECH",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="chk_mi_1",
                document_id="doc_res",
                document_name="Charan_Pilla.pdf",
                tenant_id="tenant_a",
                text=(
                    "Nov' 2026\nMeeting Intelligence | React.js| Node.js| Express.js| MySQL| LLM APIs|\n"
                    "Designed and developed an executive platform to automate multi-speaker meeting transcription.\n"
                    "Jun' 2026\nBussiness Valuation | Go| Postgres|\nBuilt valuation tool."
                ),
            )
        ],
        generation_config=GenerationConfigInput(provider="gemini", allow_extractive_fallback=True, allowed_providers=["gemini"]),
    )
    tech_resp = asyncio.run(svc.generate(tech_req, verified_tenant_id="tenant_a"))
    assert "React.js, Node.js, Express.js, MySQL, LLM APIs" in tech_resp.answer
    assert "Bussiness Valuation" not in tech_resp.answer
    assert "|" not in tech_resp.answer


def test_agent13_and_agent15_ignore_false_milestone_and_uuid_conflicts() -> None:
    ev_a13 = [
        WorkingEvidence(
            evidence_id="E1",
            chunk_id="c1",
            document_id="doc_vc",
            tenant_id="t1",
            knowledge_base_id="KB1",
            source_filename="VC.pdf",
            original_text="60 days milestone: Pitch deck readiness needs focus.",
            assembled_text="60 days milestone: Pitch deck readiness needs focus.",
            token_count=8,
            content_hash="h1",
            final_score=0.7,
        ),
        WorkingEvidence(
            evidence_id="E2",
            chunk_id="c2",
            document_id="doc_vc",
            tenant_id="t1",
            knowledge_base_id="KB1",
            source_filename="VC.pdf",
            original_text="90 days milestone: Cap Table pending audited financials.",
            assembled_text="90 days milestone: Cap Table pending audited financials.",
            token_count=8,
            content_hash="h2",
            final_score=0.7,
        ),
    ]
    _, confs_a13 = ContextConflictDetector.detect(ev_a13)
    assert confs_a13 == []

    # Agent 15 must NOT treat document UUID prefixes or phone digits as numeric policy conflicts
    confs_a15 = Agent15ConflictDetector.detect([
        EvidenceChunkInput(
            chunk_id="c1",
            document_id="97a66251-e3b7",
            tenant_id="t1",
            knowledge_base_id="KB1",
            text="[Document: Document_97a66251 | Page: 1] Cap Table readiness check.",
        ),
        EvidenceChunkInput(
            chunk_id="c2",
            document_id="97a66251-e3b7",
            tenant_id="t1",
            knowledge_base_id="KB1",
            text="Databricks Cap Table readiness check generated at localhost:3000 on 31/10/2026.",
        ),
    ])
    assert confs_a15 == []

    # True policy conflict across distinct documents IS still caught
    true_confs = Agent15ConflictDetector.detect([
        EvidenceChunkInput(chunk_id="l1", document_id="doc_2025", tenant_id="t1", knowledge_base_id="KB1", text="Annual PTO leave entitlement is 20 days per year."),
        EvidenceChunkInput(chunk_id="l2", document_id="doc_2026", tenant_id="t1", knowledge_base_id="KB1", text="Annual PTO leave entitlement is 15 days per year."),
    ])
    assert len(true_confs) == 1

    # EntityVerifier does not fail when multi-word NER span bridges verified entities across filler words
    ent_res = EntityVerifier.verify(
        claim_id="CLM-1",
        claim_text="The technologies used in Meeting Intelligence are React.js, Node.js, and MySQL.",
        evidence_texts=["Meeting Intelligence | React.js| Node.js| MySQL|"],
    )
    assert ent_res.passed is True
