"""Regression tests for university-location, company-location, person-education, and multi-chunk questions across Agents 06, 08, 12, 14, and 15."""
import asyncio
import json
from types import SimpleNamespace

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.detectors.document_requirement_detector import DocumentRequirementDetector
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    BusinessDomain,
    ClassificationMethod,
    ConversationSignal,
    DomainClassification,
    IntentClassification,
    IntentType,
)
from agents.agent_06_query_intent_routing.app.schemas.routing import RouteDecisionType
from agents.agent_06_query_intent_routing.interface import Agent06Interface
from agents.agent_08_dense_retrieval.app.api.schemas.retrieval_schema import (
    CollectionInfo,
    EmbeddingModelConfig,
)
from agents.agent_08_dense_retrieval.app.core.constants import RepresentationMode
from agents.agent_08_dense_retrieval.app.services.metadata_enricher import MetadataEnricher
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import (
    Agent12EvaluateRequest,
    EvidenceItemInput,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import EvaluationDecision
from agents.agent_12_evidence_evaluation_adaptive.app.services.evaluation_service import EvidenceEvaluationService
from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
    GenerationConfigInput,
)
from agents.agent_14_grounded_answer_generation.app.models.response_models import GenerationStatus
from agents.agent_14_grounded_answer_generation.app.providers.base import (
    BaseLLMProvider,
    ModelCapabilities,
    NormalizedProviderResponse,
    NormalizedTokenUsage,
)
from agents.agent_14_grounded_answer_generation.app.providers.provider_factory import ProviderFactory
from agents.agent_14_grounded_answer_generation.app.services.generation_service import GroundedGenerationService
from agents.agent_15_claim_verification.app.models.enums import OverallVerificationStatus
from agents.agent_15_claim_verification.interface import Agent15Interface


class _RejectingRoutingLLM:
    """Simulates an LLM claiming a factual entity query needs no internal document search."""

    is_available = True

    def generate_json(self, **kwargs):
        return {
            "requires_document_retrieval": False,
            "reason": "Public entity lookup",
            "confidence": 0.96,
        }


class _GroundedMockLLM(BaseLLMProvider):
    provider_name = "gemini"

    def __init__(self, json_reply: str) -> None:
        self.json_reply = json_reply

    def get_model_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(provider="gemini", model=model, context_window=32768, max_output_tokens=2048)

    async def generate(self, **kwargs):
        return await self.generate_structured(**kwargs)

    async def stream(self, **kwargs):
        yield self.json_reply

    async def health_check(self) -> bool:
        return True

    async def generate_structured(self, *, messages, model, json_schema, request_id, **kwargs):
        return NormalizedProviderResponse(
            provider="gemini",
            model=model,
            generated_content=self.json_reply,
            request_id=request_id,
            token_usage=NormalizedTokenUsage(input_tokens=80, output_tokens=40, total_tokens=120),
            finish_reason="stop",
            latency_ms=4.0,
        )


def _vq(query: str, *, req_id: str, tenant_id: str = "tenant_a") -> SimpleNamespace:
    return SimpleNamespace(
        request_id=req_id,
        tenant_id=tenant_id,
        user_id="usr_1",
        conversation_id="conv_loc",
        session_id="sess_loc",
        normalized_query=query,
        original_query=query,
        language="en",
        user_role="user",
        metadata=None,
    )


def _offline_factory() -> ProviderFactory:
    f = ProviderFactory()
    f._default_instances.clear()
    return f


def test_agent06_routes_location_company_and_education_queries_to_documents() -> None:
    for q in [
        "Where is Lovely Professional University located?",
        "Where is Northwind Robotics headquartered?",
        "What university and degree did Elena complete?",
    ]:
        sig = RuleClassifier.extract_signals(q)
        assert sig["has_doc_signal"] is True, f"Expected document signal for: {q}"

        # Even without rule match if a borderline LLM tries to say False, detector must guard factual queries
        det = DocumentRequirementDetector(llm_client=_RejectingRoutingLLM())
        req_res = det.detect(
            query="Where is Acme Widget Guild situated?",
            intent_res=IntentClassification(intent=IntentType.INFORMATION_RETRIEVAL, confidence=0.85, method=ClassificationMethod.RULE_BASED, reason="test"),
            domain_res=DomainClassification(domain=BusinessDomain.GENERAL, confidence=0.8, classification_method=ClassificationMethod.RULE_BASED),
            conv_signal=ConversationSignal(is_follow_up=False, is_conversational_only=False),
        )
        assert req_res.requires_document_retrieval is True

        plan = Agent06Interface.plan_from_validated_query(_vq(q, req_id=f"REQ-LOC-{abs(hash(q)) % 1000}"))
        assert plan.classification.intent == IntentType.INFORMATION_RETRIEVAL
        assert plan.requirements.document_retrieval is True
        assert plan.execution_plan.route != RouteDecisionType.GENERAL_CONVERSATION


def test_agent08_preserves_section_path_and_page_from_chroma_custom_metadata() -> None:
    hit = {
        "id": "chk_c_edu_1",
        "document_text": "Lovely Professional University Aug' 2022 - Jun' 2026\nBachelors in Computer Science - CGPA - 7.00 Phagwara, Punjab",
        "similarity_score": 0.7642,
        "distance": 0.2358,
        "metadata": {
            "chunk_id": "chk_c_edu_1",
            "document_id": "doc_resume_1",
            "tenant_id": "tenant_a",
            "page_number": 1,
            "section": "",
            "__json_custom_metadata": json.dumps(
                {
                    "section_path": "Document_1dd41182 > General > Education",
                    "parent_id": "chk_p_edu_1",
                    "page_number": 1,
                }
            ),
        },
    }
    mock_db = SimpleNamespace(
        execute=lambda *a, **kw: SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [])),
        query=lambda *a, **kw: SimpleNamespace(filter=lambda *fa, **fkw: SimpleNamespace(all=lambda: [])),
    )
    cands = MetadataEnricher.build_candidates(
        db=mock_db,
        tenant_id="tenant_a",
        query_id="Q-1",
        originating_query_id="Q-0",
        hits=[hit],
        model_cfg=EmbeddingModelConfig(
            model_id="bge-small",
            model_name="BAAI/bge-small-en-v1.5",
            model_version="v1",
            dimensions=384,
            collection_name="rag_chunks_bge_small_v1",
        ),
        collection_info=CollectionInfo(
            collection_name="rag_chunks_bge_small_v1",
            backend="chroma",
            exists=True,
            dimensions=384,
            distance_metric="cosine",
        ),
        representation=RepresentationMode.CHILD,
    )
    assert len(cands) == 1
    assert cands[0].source.page_number == 1
    assert cands[0].source.section_title == "Document_1dd41182 > General > Education"


def test_university_company_and_person_education_grounded_qa() -> None:
    cases = [
        (
            "Where is Lovely Professional University located?",
            "Resume.pdf",
            "EDUCATION\nLovely Professional University Aug' 2022 - Jun' 2026\nBachelors in Computer Science - CGPA - 7.00 Phagwara, Punjab.",
            '{"answer": "Lovely Professional University is located in Phagwara, Punjab [chk_1].", "status": "ANSWERED", "claims": [{"claim_id": "CLM-001", "text": "Lovely Professional University is located in Phagwara, Punjab.", "citations": ["chk_1"]}], "limitations": []}',
            ("Phagwara", "Punjab"),
        ),
        (
            "Where is Northwind Robotics headquartered?",
            "Company_Profile.pdf",
            "ABOUT NORTHWIND ROBOTICS\nNorthwind Robotics Inc. is headquartered at 420 Harbor Way, Boston, Massachusetts.",
            '{"answer": "Northwind Robotics is headquartered at 420 Harbor Way, Boston, Massachusetts [chk_1].", "status": "ANSWERED", "claims": [{"claim_id": "CLM-001", "text": "Northwind Robotics is headquartered at 420 Harbor Way, Boston, Massachusetts.", "citations": ["chk_1"]}], "limitations": []}',
            ("Boston", "Massachusetts"),
        ),
        (
            "What degree and university did Elena complete?",
            "Elena_CV.pdf",
            "EDUCATION\nElena Vance completed her M.S. in Computer Science at Stanford University in Stanford, California with a 3.85 GPA.",
            '{"answer": "Elena Vance completed an M.S. in Computer Science at Stanford University (3.85 GPA) [chk_1].", "status": "ANSWERED", "claims": [{"claim_id": "CLM-001", "text": "Elena Vance completed an M.S. in Computer Science at Stanford University with a 3.85 GPA.", "citations": ["chk_1"]}], "limitations": []}',
            ("Stanford University", "M.S. in Computer Science"),
        ),
    ]

    for idx, (query, doc_name, chunk_txt, mock_reply, expected_tokens) in enumerate(cases, start=1):
        # Verify Agent 12 selects the chunk cleanly
        a12 = EvidenceEvaluationService(persist_to_db=False).evaluate(
            Agent12EvaluateRequest(
                request_id=f"REQ-ENTITY-{idx}",
                tenant_id="tenant_a",
                original_query=query,
                retrieved_evidence=[
                    EvidenceItemInput(
                        chunk_id="chk_1",
                        document_id=f"doc_{idx}",
                        tenant_id="tenant_a",
                        chunk_text=chunk_txt,
                        retrieval_score=0.75,
                        reranking_score=0.92,
                        retrieval_source="dense,sparse",
                        retrieval_sources=["dense", "sparse"],
                        page_number=1,
                        section_metadata={"section_path": "Education", "document_name": doc_name},
                    )
                ],
            )
        )
        assert a12.decision in {EvaluationDecision.PASS_TO_GENERATION, EvaluationDecision.PARTIAL_GENERATION}
        assert [s.chunk_id for s in a12.selected_evidence] == ["chk_1"]

        factory = _offline_factory()
        factory.register_provider("gemini", _GroundedMockLLM(mock_reply))
        svc = GroundedGenerationService(factory=factory, persist_to_db=False)
        req = Agent14GenerateRequest(
            request_id=f"REQ-ENTITY-{idx}",
            tenant_id="tenant_a",
            original_query=query,
            context_package_id=f"CTX-ENTITY-{idx}",
            evidence=[
                ContextEvidenceItemInput(
                    chunk_id="chk_1",
                    document_id=f"doc_{idx}",
                    document_name=doc_name,
                    tenant_id="tenant_a",
                    page=1,
                    section="Education",
                    text=chunk_txt,
                )
            ],
            generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"]),
        )
        gen = asyncio.run(svc.generate(req, verified_tenant_id="tenant_a"))
        assert gen.status == GenerationStatus.ANSWERED
        assert gen.citations and gen.citations[0].page == 1
        for tok in expected_tokens:
            assert tok in gen.answer

        rep = Agent15Interface.verify_from_upstream(
            request_id=f"REQ-ENTITY-{idx}",
            tenant_id="tenant_a",
            query=query,
            agent14_response=gen,
            fallback_evidence_items=[{"chunk_id": "chk_1", "document_id": f"doc_{idx}", "tenant_id": "tenant_a", "text": chunk_txt}],
            require_citations=True,
        )
        assert rep.overall_status in {OverallVerificationStatus.VERIFIED, OverallVerificationStatus.VERIFIED_WITH_CAVEATS}


def test_multichunk_distributed_facts_and_tenant_isolation() -> None:
    c1 = "Apex Logistics operates regional engineering offices in Austin, Texas and Denver, Colorado."
    c2 = "Office Stipend Policy: Employees assigned to Apex Logistics regional engineering offices receive an annual commute stipend of $1,200."
    query = "Where are Apex Logistics offices located and what commute stipend do employees receive?"

    a12 = EvidenceEvaluationService(persist_to_db=False).evaluate(
        Agent12EvaluateRequest(
            request_id="REQ-MULTI-1",
            tenant_id="tenant_a",
            original_query=query,
            retrieved_evidence=[
                EvidenceItemInput(
                    chunk_id="chk_m1",
                    document_id="doc_apex",
                    tenant_id="tenant_a",
                    chunk_text=c1,
                    retrieval_score=0.78,
                    reranking_score=0.90,
                    retrieval_source="dense,sparse",
                    retrieval_sources=["dense", "sparse"],
                    page_number=1,
                    section_metadata={"section_path": "Offices", "document_name": "Apex_Guide.pdf"},
                ),
                EvidenceItemInput(
                    chunk_id="chk_m2",
                    document_id="doc_apex",
                    tenant_id="tenant_a",
                    chunk_text=c2,
                    retrieval_score=0.76,
                    reranking_score=0.88,
                    retrieval_source="dense,sparse",
                    retrieval_sources=["dense", "sparse"],
                    page_number=4,
                    section_metadata={"section_path": "Benefits", "document_name": "Apex_Guide.pdf"},
                ),
            ],
        )
    )
    assert a12.decision in {EvaluationDecision.PASS_TO_GENERATION, EvaluationDecision.PARTIAL_GENERATION}
    assert {"chk_m1", "chk_m2"}.issubset({s.chunk_id for s in a12.selected_evidence})

    mock_reply = (
        '{"answer": "Apex Logistics offices are located in Austin, Texas and Denver, Colorado [chk_m1], and employees receive an annual commute stipend of $1,200 [chk_m2].", '
        '"status": "ANSWERED", '
        '"claims": ['
        '{"claim_id": "CLM-001", "text": "Apex Logistics offices are located in Austin, Texas and Denver, Colorado.", "citations": ["chk_m1"]}, '
        '{"claim_id": "CLM-002", "text": "Employees at Apex Logistics offices receive an annual commute stipend of $1,200.", "citations": ["chk_m2"]}'
        '], "limitations": []}'
    )
    factory = _offline_factory()
    factory.register_provider("gemini", _GroundedMockLLM(mock_reply))
    svc = GroundedGenerationService(factory=factory, persist_to_db=False)
    req = Agent14GenerateRequest(
        request_id="REQ-MULTI-1",
        tenant_id="tenant_a",
        original_query=query,
        context_package_id="CTX-MULTI-1",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="chk_m1",
                document_id="doc_apex",
                document_name="Apex_Guide.pdf",
                tenant_id="tenant_a",
                page=1,
                section="Offices",
                text=c1,
            ),
            ContextEvidenceItemInput(
                chunk_id="chk_m2",
                document_id="doc_apex",
                document_name="Apex_Guide.pdf",
                tenant_id="tenant_a",
                page=4,
                section="Benefits",
                text=c2,
            ),
        ],
        generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"]),
    )
    gen = asyncio.run(svc.generate(req, verified_tenant_id="tenant_a"))
    assert gen.status == GenerationStatus.ANSWERED
    assert {c.chunk_id for c in gen.citations} == {"chk_m1", "chk_m2"}

    rep = Agent15Interface.verify_from_upstream(
        request_id="REQ-MULTI-1",
        tenant_id="tenant_a",
        query=query,
        agent14_response=gen,
        fallback_evidence_items=[
            {"chunk_id": "chk_m1", "document_id": "doc_apex", "tenant_id": "tenant_a", "text": c1},
            {"chunk_id": "chk_m2", "document_id": "doc_apex", "tenant_id": "tenant_a", "text": c2},
        ],
        require_citations=True,
    )
    assert rep.overall_status in {OverallVerificationStatus.VERIFIED, OverallVerificationStatus.VERIFIED_WITH_CAVEATS}

    # Tenant isolation check
    sec = asyncio.run(svc.generate(req, verified_tenant_id="tenant_b"))
    assert sec.status == GenerationStatus.SECURITY_BLOCKED


def test_dash_separated_cgpa_and_percentage_not_treated_as_negative() -> None:
    from agents.agent_15_claim_verification.app.utils.number_utils import extract_quantities
    from decimal import Decimal

    ev_txt = "EDUCATION\nLovely Professional University Aug' 2022 - Jun' 2026\nBachelors in Computer Science - CGPA - 7.00 Phagwara, Punjab\nIntermediate - Percentage - 85.3%"
    qtys = extract_quantities(ev_txt)
    vals = [q.value for q in qtys]
    assert Decimal("7") in vals and Decimal("-7") not in vals
    assert Decimal("85.3") in vals and Decimal("-85.3") not in vals

    neg_qtys = extract_quantities("Net loss was -7.00 and -$50 (500).")
    neg_vals = [q.value for q in neg_qtys]
    assert neg_vals == [Decimal("-7"), Decimal("-50"), Decimal("-500")]

    query = "what is the charan's cgpa"
    mock_reply = (
        '{"answer": "Charan\'s CGPA for his Bachelors in Computer Science at Lovely Professional University is 7.00 [chk_edu].", '
        '"status": "ANSWERED", '
        '"claims": [{"claim_id": "CLM-001", "text": "Charan\'s CGPA is 7.00.", "citations": ["chk_edu"]}], "limitations": []}'
    )
    factory = _offline_factory()
    factory.register_provider("gemini", _GroundedMockLLM(mock_reply))
    svc = GroundedGenerationService(factory=factory, persist_to_db=False)
    req = Agent14GenerateRequest(
        request_id="REQ-CGPA-1",
        tenant_id="tenant_a",
        original_query=query,
        context_package_id="CTX-CGPA-1",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="chk_edu",
                document_id="doc_resume",
                document_name="Charan_Pilla.pdf",
                tenant_id="tenant_a",
                page=1,
                section="Education",
                text=ev_txt,
            )
        ],
        generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"]),
    )
    gen = asyncio.run(svc.generate(req, verified_tenant_id="tenant_a"))
    assert gen.status == GenerationStatus.ANSWERED
    assert "7.00" in gen.answer

    rep = Agent15Interface.verify_from_upstream(
        request_id="REQ-CGPA-1",
        tenant_id="tenant_a",
        query=query,
        agent14_response=gen,
        fallback_evidence_items=[{"chunk_id": "chk_edu", "document_id": "doc_resume", "document_name": "Charan_Pilla.pdf", "tenant_id": "tenant_a", "text": ev_txt}],
        require_citations=True,
    )
    assert rep.overall_status == OverallVerificationStatus.VERIFIED


def test_followup_guard_and_sasi_collage_typo_and_abstention_preservation() -> None:
    from agents.agent_06_query_intent_routing.app.classifiers.followup_classifier import FollowUpClassifier
    from agents.agent_06_query_intent_routing.app.schemas.request import ConversationTurn

    class _OvereagerFollowupLLM:
        is_available = True

        def generate_json(self, **kwargs):
            return {
                "category": "FOLLOW_UP",
                "is_conversational_only": False,
                "is_follow_up": True,
                "reconstructed_query": "what is the charan's cgpa",
                "confidence": 0.85,
            }

    sig = FollowUpClassifier(llm_client=_OvereagerFollowupLLM()).classify(
        "what is the charan's cgpa",
        history=[ConversationTurn(role="user", content="where is lovely professional university located")],
    )
    assert sig.is_follow_up is False
    assert sig.category == "NONE"

    # Typo query: "where is sasi junior collage located" -> Agent 12 passes & Agent 14+15 verify
    ev_edu = (
        "Lovely Professional University Aug' 2022 - Jun' 2026\n"
        "Bachelors in Computer Science - CGPA - 7.00 Phagwara, Punjab\n"
        "Sasi Junior College Jul' 2020 - May' 2022\n"
        "Intermediate - Percentage - 85.3%. Mandapeta, Andhra Pradesh"
    )
    q_sasi = "where is sasi junior collage located"
    a12 = EvidenceEvaluationService(persist_to_db=False).evaluate(
        Agent12EvaluateRequest(
            request_id="REQ-SASI-TYPO",
            tenant_id="tenant_a",
            original_query=q_sasi,
            retrieved_evidence=[
                EvidenceItemInput(
                    chunk_id="chk_edu",
                    document_id="doc_resume",
                    tenant_id="tenant_a",
                    chunk_text=ev_edu,
                    retrieval_score=0.63,
                    reranking_score=0.0445,
                    retrieval_source="dense,sparse",
                    retrieval_sources=["dense", "sparse"],
                    page_number=1,
                    section_metadata={"section_path": "Education", "document_name": "Charan_Pilla.pdf"},
                )
            ],
        )
    )
    assert a12.decision in {EvaluationDecision.PASS_TO_GENERATION, EvaluationDecision.PARTIAL_GENERATION}
    assert [s.chunk_id for s in a12.selected_evidence] == ["chk_edu"]

    # Explicit INSUFFICIENT_EVIDENCE abstention message from LLM must be preserved
    abst_reply = (
        '{"answer": "The uploaded documents do not specify that figure.", '
        '"status": "INSUFFICIENT_EVIDENCE", '
        '"claims": [{"claim_id": "CLM-001", "text": "The uploaded documents do not specify that figure.", "citations": []}], '
        '"limitations": ["Missing figure"]}'
    )
    factory = _offline_factory()
    factory.register_provider("gemini", _GroundedMockLLM(abst_reply))
    svc = GroundedGenerationService(factory=factory, persist_to_db=False)
    req = Agent14GenerateRequest(
        request_id="REQ-ABST-1",
        tenant_id="tenant_a",
        original_query="What is the company parking fee?",
        context_package_id="CTX-ABST-1",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="chk_edu",
                document_id="doc_resume",
                document_name="Charan_Pilla.pdf",
                tenant_id="tenant_a",
                page=1,
                text=ev_edu,
            )
        ],
        generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"]),
    )
    gen = asyncio.run(svc.generate(req, verified_tenant_id="tenant_a"))
    assert gen.status == GenerationStatus.INSUFFICIENT_EVIDENCE
    assert gen.answer == "The uploaded documents do not specify that figure."
