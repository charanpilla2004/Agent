"""Regression tests for Strict Query Scope Control across Agents 07, 13, 14, and 15."""
import asyncio
from types import SimpleNamespace

from agents.agent_06_query_intent_routing.app.schemas.classification import IntentType
from agents.agent_06_query_intent_routing.interface import Agent06Interface
from agents.agent_07_query_transformation_decomposition.interface import Agent07Interface
from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
    GenerationConfigInput,
)
from agents.agent_14_grounded_answer_generation.app.models.response_models import GenerationStatus
from agents.agent_14_grounded_answer_generation.app.prompts.prompt_builder import PromptMessageBuilder
from agents.agent_14_grounded_answer_generation.app.providers.base import (
    BaseLLMProvider,
    ModelCapabilities,
    NormalizedProviderResponse,
    NormalizedTokenUsage,
    ProviderMessage,
)
from agents.agent_14_grounded_answer_generation.app.providers.provider_factory import ProviderFactory
from agents.agent_14_grounded_answer_generation.app.services.generation_service import GroundedGenerationService
from agents.agent_15_claim_verification.interface import Agent15Interface
from agents.agent_15_claim_verification.app.models.enums import OverallVerificationStatus


FULL_PROJECT_CHUNK = """Project Overview:
Meeting Intelligence is an AI-powered executive meeting analysis platform that automates multi-speaker transcription and attendance tracking.

Technology Stack:
- React.js frontend dashboard
- Node.js and Express.js REST APIs
- MySQL relational database
- External LLM APIs for summarization

Architecture:
The system follows a client-server microservices architecture where the React frontend sends audio streams through an API gateway to transcription workers, persists structured notes in MySQL, and queries LLM services asynchronously.

Key Features:
- Multi-speaker real-time meeting transcription
- Automated participant identification
- Seven-bucket operational categorization for action items and blockers
- Immutable compliance audit trail

Business Benefits:
- Reduces manual meeting note-taking effort by 70%
- Accelerates follow-up accountability across engineering and executive teams
- Improves regulatory compliance audit readiness

Challenges:
- Audio diarization accuracy degrades in high-background-noise rooms
- High concurrency spikes require asynchronous worker queueing"""


def _make_req(
    query: str,
    *,
    chunk_text: str = FULL_PROJECT_CHUNK,
    chunk_id: str = "chk_mi_full",
    doc_id: str = "doc_mi",
    tenant_id: str = "tenant_a",
    allow_fallback: bool = True,
    extra_chunks: list[ContextEvidenceItemInput] | None = None,
) -> Agent14GenerateRequest:
    evs = [
        ContextEvidenceItemInput(
            chunk_id=chunk_id,
            document_id=doc_id,
            document_name="Meeting_Intelligence_Spec.pdf",
            tenant_id=tenant_id,
            page=1,
            text=chunk_text,
        )
    ]
    if extra_chunks:
        evs.extend(extra_chunks)
    return Agent14GenerateRequest(
        request_id=f"REQ-SCOPE-{abs(hash(query)) % 10000}",
        tenant_id=tenant_id,
        original_query=query,
        context_package_id="CTX-SCOPE-1",
        evidence=evs,
        generation_config=GenerationConfigInput(
            provider="gemini",
            allowed_providers=["gemini"],
            allow_extractive_fallback=allow_fallback,
        ),
    )


class _ScopedMockLLM(BaseLLMProvider):
    provider_name = "gemini"

    def __init__(self, json_reply: str) -> None:
        self.json_reply = json_reply
        self.captured: list[ProviderMessage] = []

    def get_model_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(provider="gemini", model=model, context_window=32768, max_output_tokens=2048)

    async def generate(self, **kwargs):
        return await self.generate_structured(**kwargs)

    async def stream(self, **kwargs):
        yield self.json_reply

    async def health_check(self) -> bool:
        return True

    async def generate_structured(self, *, messages, model, json_schema, request_id, **kwargs):
        self.captured = list(messages)
        return NormalizedProviderResponse(
            provider="gemini",
            model=model,
            generated_content=self.json_reply,
            request_id=request_id,
            token_usage=NormalizedTokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
            finish_reason="stop",
            latency_ms=8.0,
        )


def _offline_service() -> GroundedGenerationService:
    # Empty factory with cleared defaults forces deterministic scoped extractive fallback cleanly
    factory = ProviderFactory()
    factory._default_instances.clear()
    return GroundedGenerationService(factory=factory, persist_to_db=False)


def test_strict_single_attribute_isolation_and_exclusion() -> None:
    svc = _offline_service()

    # 1. What is Meeting Intelligence? -> Overview ONLY
    r_def = asyncio.run(svc.generate(_make_req("What is Meeting Intelligence?"), verified_tenant_id="tenant_a"))
    assert r_def.status == GenerationStatus.ANSWERED
    assert "AI-powered executive meeting analysis platform" in r_def.answer
    assert "diarization" not in r_def.answer.lower()
    assert "70%" not in r_def.answer
    assert "microservices" not in r_def.answer.lower()

    # 2. Tech stack ONLY -> must exclude overview, architecture, features, benefits, challenges
    r_tech = asyncio.run(svc.generate(_make_req("What technologies were used in Meeting Intelligence?"), verified_tenant_id="tenant_a"))
    assert r_tech.status == GenerationStatus.ANSWERED
    assert "React.js" in r_tech.answer
    assert "MySQL" in r_tech.answer
    assert "microservices architecture" not in r_tech.answer.lower()
    assert "70%" not in r_tech.answer
    assert "diarization" not in r_tech.answer.lower()
    assert "audit trail" not in r_tech.answer.lower()

    # 3. Architecture ONLY
    r_arch = asyncio.run(svc.generate(_make_req("Explain its architecture."), verified_tenant_id="tenant_a"))
    assert r_arch.status == GenerationStatus.ANSWERED
    assert "client-server microservices" in r_arch.answer.lower()
    assert "70%" not in r_arch.answer
    assert "diarization" not in r_arch.answer.lower()

    # 4. Key Features ONLY (bulleted dynamic formatting)
    r_feat = asyncio.run(svc.generate(_make_req("List its key features."), verified_tenant_id="tenant_a"))
    assert r_feat.status == GenerationStatus.ANSWERED
    assert "transcription" in r_feat.answer.lower()
    assert "audit trail" in r_feat.answer.lower()
    assert "\n- " in r_feat.answer or r_feat.answer.startswith("- ")
    assert "70%" not in r_feat.answer
    assert "diarization" not in r_feat.answer.lower()

    # 5. Business Benefits ONLY
    r_ben = asyncio.run(svc.generate(_make_req("What are its business benefits?"), verified_tenant_id="tenant_a"))
    assert r_ben.status == GenerationStatus.ANSWERED
    assert "70%" in r_ben.answer
    assert "compliance audit readiness" in r_ben.answer.lower()
    assert "React.js" not in r_ben.answer
    assert "diarization" not in r_ben.answer.lower()

    # 6. Complete project -> includes ALL sections structured clearly
    r_all = asyncio.run(svc.generate(_make_req("Explain the complete project."), verified_tenant_id="tenant_a"))
    assert r_all.status == GenerationStatus.ANSWERED
    assert "**Overview**" in r_all.answer
    assert "**Technology Stack**" in r_all.answer
    assert "**Architecture**" in r_all.answer
    assert "**Key Features**" in r_all.answer
    assert "**Business Benefits**" in r_all.answer
    assert "**Challenges & Limitations**" in r_all.answer


def test_multi_attribute_missing_and_partial_scope() -> None:
    svc = _offline_service()

    # Multi-attribute: tech stack + business benefits ONLY
    r_multi = asyncio.run(
        svc.generate(
            _make_req("What is the tech stack and business benefits of Meeting Intelligence?"),
            verified_tenant_id="tenant_a",
        )
    )
    assert r_multi.status == GenerationStatus.ANSWERED
    assert "**Technology Stack**" in r_multi.answer
    assert "**Business Benefits**" in r_multi.answer
    assert "React.js" in r_multi.answer
    assert "70%" in r_multi.answer
    assert "**Architecture**" not in r_multi.answer
    assert "**Challenges" not in r_multi.answer

    # Missing attribute: Pricing is NOT in FULL_PROJECT_CHUNK
    r_miss = asyncio.run(
        svc.generate(
            _make_req("What is the pricing of Meeting Intelligence?"),
            verified_tenant_id="tenant_a",
        )
    )
    assert r_miss.status == GenerationStatus.INSUFFICIENT_EVIDENCE
    assert "pricing" in r_miss.answer.lower()
    assert "do not contain" in r_miss.answer.lower()
    assert "React.js" not in r_miss.answer

    # Partial multi-attribute: tech stack exists, pricing missing
    r_part = asyncio.run(
        svc.generate(
            _make_req("What is the tech stack and pricing of Meeting Intelligence?"),
            verified_tenant_id="tenant_a",
        )
    )
    assert r_part.status == GenerationStatus.PARTIALLY_ANSWERED
    assert "React.js" in r_part.answer
    assert "pricing" in r_part.answer.lower()
    assert "could not be found" in r_part.answer.lower()


def test_ambiguous_pronoun_and_followup_resolution() -> None:
    # 1. Agent 14 ambiguity check when multiple projects are present and query uses unresolved "its"
    svc = _offline_service()
    extra_project = ContextEvidenceItemInput(
        chunk_id="chk_payroll",
        document_id="doc_payroll",
        document_name="Payroll_Engine.pdf",
        tenant_id="tenant_a",
        page=1,
        text="Payroll Automation | Python| FastAPI| PostgreSQL|\nAutomates employee salary disbursements.",
    )
    resume_project = (
        "Meeting Intelligence | React.js| Node.js| MySQL|\n"
        "Automates multi-speaker meeting transcription."
    )
    r_ambig = asyncio.run(
        svc.generate(
            _make_req(
                "What is its tech stack?",
                chunk_text=resume_project,
                extra_chunks=[extra_project],
            ),
            verified_tenant_id="tenant_a",
        )
    )
    assert r_ambig.status == GenerationStatus.INSUFFICIENT_EVIDENCE
    assert "multiple items" in r_ambig.answer.lower() or "clarify" in r_ambig.answer.lower()

    # 2. Agent 07 FollowUpResolver via Agent07Interface:
    # Empty history with "What is its tech stack?" must ask clarification even when Agent 06 picks non-GENERAL domain!
    vq = SimpleNamespace(
        request_id="REQ-FU-1",
        tenant_id="tenant_a",
        user_id="user_1",
        conversation_id="conv_1",
        normalized_query="What is its tech stack?",
        original_query="What is its tech stack?",
        trace_id="TR-1",
        user_role="user",
    )
    mock_route = SimpleNamespace(
        classification=SimpleNamespace(intent="INFORMATION_RETRIEVAL", query_type="DOCUMENT_QUERY", domain="IT", subdomain=None),
        query_processing=SimpleNamespace(decomposition_required=False, rag_fusion_required=False),
        execution_plan=SimpleNamespace(knowledge_base_ids=[], document_ids=[]),
        complexity=SimpleNamespace(level=SimpleNamespace(value="SIMPLE")),
    )
    a7_no_hist = Agent07Interface.transform_from_upstream(
        validated_query=vq,
        routing_plan=mock_route,
        conversation_messages=[],
    )
    assert a7_no_hist.status == "NEEDS_CLARIFICATION"

    # With prior turn "What is Meeting Intelligence?", "its" resolves cleanly to Meeting Intelligence
    a7_with_hist = Agent07Interface.transform_from_upstream(
        validated_query=vq,
        routing_plan=mock_route,
        conversation_messages=[{"role": "user", "content": "What is Meeting Intelligence?"}],
    )
    assert a7_with_hist.status == "COMPLETED"
    assert "meeting intelligence" in a7_with_hist.resolved_query.lower()


def test_llm_scope_prompt_and_output_guard_with_agent15() -> None:
    # Verify prompt includes STRICT_QUERY_SCOPE_PLAN
    req = _make_req("What technologies were used in Meeting Intelligence?")
    msgs, _, _ = PromptMessageBuilder.build(request=req, profile="single_document")
    dev_msg = "\n".join(m.content for m in msgs if m.role == "developer")
    assert "STRICT_QUERY_SCOPE_PLAN:" in dev_msg
    assert "REQUESTED_SCOPE_ONLY: Technology Stack" in dev_msg

    # Verify LLM output guard strips unrequested excluded headings emitted by an over-eager LLM
    leaky_json = (
        '{"answer": "**Technology Stack**\\n- React.js, Node.js, Express.js, MySQL, and LLM APIs [chk_mi_full]\\n\\n'
        '**Business Benefits**\\n- Reduces manual meeting note-taking effort by 70% [chk_mi_full]", '
        '"status": "ANSWERED", '
        '"claims": ['
        '{"claim_id": "CLM-001", "text": "Meeting Intelligence uses React.js, Node.js, Express.js, MySQL, and LLM APIs.", "citations": ["chk_mi_full"]}, '
        '{"claim_id": "CLM-002", "text": "Business Benefits: Reduces manual meeting note-taking effort by 70%.", "citations": ["chk_mi_full"]}'
        '], "limitations": []}'
    )
    factory = ProviderFactory()
    factory.register_provider("gemini", _ScopedMockLLM(leaky_json))
    svc = GroundedGenerationService(factory=factory, persist_to_db=False)
    gen_resp = asyncio.run(svc.generate(req, verified_tenant_id="tenant_a"))
    assert "React.js" in gen_resp.answer
    assert "70%" not in gen_resp.answer
    assert "**Business Benefits**" not in gen_resp.answer

    # Pass Agent 14 scoped output through Agent 15 verification cleanly
    a15_report = Agent15Interface.verify_from_upstream(
        request_id="REQ-A15-SCOPE",
        tenant_id="tenant_a",
        query="What technologies were used in Meeting Intelligence?",
        agent14_response=gen_resp,
        fallback_evidence_items=[{"chunk_id": "chk_mi_full", "document_id": "doc_mi", "text": FULL_PROJECT_CHUNK}],
        require_citations=True,
    )
    assert a15_report.overall_status in {
        OverallVerificationStatus.VERIFIED,
        OverallVerificationStatus.VERIFIED_WITH_CAVEATS,
    }


def test_scope_controller_preserves_tenant_isolation() -> None:
    svc = _offline_service()
    cross_tenant_req = _make_req(
        "What technologies were used in Meeting Intelligence?",
        tenant_id="tenant_b",
    )
    res = asyncio.run(svc.generate(cross_tenant_req, verified_tenant_id="tenant_a"))
    assert res.status == GenerationStatus.SECURITY_BLOCKED


def test_cxo_os_typo_and_low_ce_logit_calibration_end_to_end() -> None:
    from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import (
        Agent12EvaluateRequest,
        EvidenceItemInput,
    )
    from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import EvaluationDecision
    from agents.agent_12_evidence_evaluation_adaptive.app.services.evaluation_service import EvidenceEvaluationService

    cxo_chunk = (
        "- buckets, extracting verified action items, project blockers, and confirmed decisions.\n"
        "CXO OS| | React.js|Node.js|Express.js |MySQL| LLM APIs| Aug' 2026"
    )
    a12_req = Agent12EvaluateRequest(
        request_id="REQ-CXO-TYPO",
        tenant_id="tenant_a",
        original_query="what are the techinal stack used in cxo os application",
        retrieved_evidence=[
            EvidenceItemInput(
                chunk_id="chk_cxo",
                document_id="doc_res",
                tenant_id="tenant_a",
                chunk_text=cxo_chunk,
                retrieval_score=0.698,
                reranking_score=0.01201,
                retrieval_source="dense,sparse",
                retrieval_sources=["dense", "sparse"],
            ),
            EvidenceItemInput(
                chunk_id="chk_other",
                document_id="doc_res",
                tenant_id="tenant_a",
                chunk_text="Education: Lovely Professional University CGPA 7.00.",
                retrieval_score=0.45,
                reranking_score=0.00003,
                retrieval_source="dense",
                retrieval_sources=["dense"],
            ),
        ],
    )
    a12_resp = EvidenceEvaluationService(persist_to_db=False).evaluate(a12_req)
    assert a12_resp.decision == EvaluationDecision.PASS_TO_GENERATION
    assert any(e.chunk_id == "chk_cxo" for e in a12_resp.selected_evidence)

    svc = _offline_service()
    res = asyncio.run(
        svc.generate(
            _make_req("what are the techinal stack used in cxo os application", chunk_text=cxo_chunk, chunk_id="chk_cxo"),
            verified_tenant_id="tenant_a",
        )
    )
    assert res.status == GenerationStatus.ANSWERED
    assert "React.js" in res.answer and "MySQL" in res.answer and "LLM APIs" in res.answer
    assert "Aug" not in res.answer
    assert "action items" not in res.answer.lower()


def test_achievements_typo_and_metadata_entity_support() -> None:
    from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import (
        Agent12EvaluateRequest,
        EvidenceItemInput,
    )
    from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import EvaluationDecision
    from agents.agent_12_evidence_evaluation_adaptive.app.services.evaluation_service import EvidenceEvaluationService

    ach_chunk = (
        "- Achieved top 10% in the NXT WAVE DSA contest Nov' 2024\n"
        "- Solved 300+ problems on Data Structures and Algorithms."
    )
    a12_req = Agent12EvaluateRequest(
        request_id="REQ-ACH-TYPO",
        tenant_id="tenant_a",
        original_query="what are the achivements done by charan",
        retrieved_evidence=[
            EvidenceItemInput(
                chunk_id="chk_ach",
                document_id="doc_res",
                tenant_id="tenant_a",
                chunk_text=ach_chunk,
                retrieval_score=0.552,
                reranking_score=0.000538,
                retrieval_source="sparse",
                retrieval_sources=["sparse"],
                section_metadata={"document_name": "Charan_Pilla.pdf", "section_title": "ACHIEVEMENTS"},
            ),
            EvidenceItemInput(
                chunk_id="chk_unrelated",
                document_id="doc_pos",
                tenant_id="tenant_a",
                chunk_text="POS billing invoice guide covers barcode scanner calibration.",
                retrieval_score=0.32,
                reranking_score=0.00001,
                retrieval_source="dense",
                retrieval_sources=["dense"],
                section_metadata={"document_name": "Billing_POS_System_Guide.pdf"},
            ),
        ],
    )
    a12_resp = EvidenceEvaluationService(persist_to_db=False).evaluate(a12_req)
    assert a12_resp.decision == EvaluationDecision.PASS_TO_GENERATION
    assert any(e.chunk_id == "chk_ach" for e in a12_resp.selected_evidence)

    svc = _offline_service()
    res = asyncio.run(
        svc.generate(
            _make_req("what are the achivements done by charan", chunk_text=ach_chunk, chunk_id="chk_ach"),
            verified_tenant_id="tenant_a",
        )
    )
    assert res.status == GenerationStatus.ANSWERED
    assert "NXT WAVE DSA contest" in res.answer
    assert "300+ problems" in res.answer
