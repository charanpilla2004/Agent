"""Regression tests for independent first-query retrieval, counting, comparison, and verification across Agents 06, 07, 12, 14, and 15."""
import asyncio
from types import SimpleNamespace

from agents.agent_06_query_intent_routing.app.schemas.classification import IntentType
from agents.agent_06_query_intent_routing.interface import Agent06Interface
from agents.agent_07_query_transformation_decomposition.interface import Agent07Interface
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import (
    Agent12EvaluateRequest,
    DecompositionComponentInput,
    EvidenceItemInput,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import EvaluationDecision
from agents.agent_12_evidence_evaluation_adaptive.app.services.evaluation_service import EvidenceEvaluationService
from agents.agent_14_grounded_answer_generation.app.grounding.numerical_validator import NumericalValidator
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
from agents.agent_15_claim_verification.app.core.nli_verifier import NliVerifier
from agents.agent_15_claim_verification.app.core.numerical_verifier import NumericalVerifier
from agents.agent_15_claim_verification.app.models.enums import NliLabel, OverallVerificationStatus
from agents.agent_15_claim_verification.interface import Agent15Interface


CXO_CHUNK = (
    "PROJECTS\n"
    "CXO OS| | React.js|Node.js|Express.js |MySQL| LLM APIs| Aug' 2026\n"
    "- Designed an enterprise executive operating system integrating company workflows."
)

MEETING_CHUNK = (
    "PROJECTS\n"
    "Meeting Intelligence | React.js| Node.js| Express.js| MySQL| LLM APIs| REST APIs| Nov' 2026\n"
    "- Designed and developed an executive platform to automate multi-speaker meeting transcription."
)


class _StubLLM(BaseLLMProvider):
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
            token_usage=NormalizedTokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
            finish_reason="stop",
            latency_ms=5.0,
        )


def _vq(query: str, *, req_id: str = "REQ-IND-1", tenant_id: str = "tenant_a") -> SimpleNamespace:
    return SimpleNamespace(
        request_id=req_id,
        tenant_id=tenant_id,
        user_id="user_1",
        conversation_id="conv_1",
        session_id="sess_1",
        normalized_query=query,
        original_query=query,
        language="en",
        user_role="user",
        metadata=None,
    )


def _make_gen_req(
    query: str,
    *,
    chunks: list[tuple[str, str]],
    tenant_id: str = "tenant_a",
) -> Agent14GenerateRequest:
    evs = [
        ContextEvidenceItemInput(
            chunk_id=cid,
            document_id="doc_resume",
            document_name="Resume.pdf",
            tenant_id=tenant_id,
            page=1,
            text=txt,
        )
        for cid, txt in chunks
    ]
    return Agent14GenerateRequest(
        request_id=f"REQ-{abs(hash(query)) % 100000}",
        tenant_id=tenant_id,
        original_query=query,
        context_package_id="CTX-IND-1",
        evidence=evs,
        generation_config=GenerationConfigInput(
            provider="gemini",
            allowed_providers=["gemini"],
            allow_extractive_fallback=True,
        ),
    )


def test_agent06_document_counting_vs_sql_routing() -> None:
    # Document-scoped counting query as very first query must classify as INFORMATION_RETRIEVAL and require document retrieval
    r_doc = Agent06Interface.plan_from_validated_query(_vq("How many skills are used in CXO OS?", req_id="REQ-A6-DOC"))
    assert r_doc.classification.intent == IntentType.INFORMATION_RETRIEVAL
    assert r_doc.requirements.document_retrieval is True
    assert r_doc.execution_plan.route != "SQL_EXECUTION"

    # Follow-up counting technologies must also require document retrieval (not SQL)
    r_tech = Agent06Interface.plan_from_validated_query(
        _vq("How many of those technologies are backend technologies?", req_id="REQ-A6-TECH")
    )
    assert r_tech.requirements.document_retrieval is True
    assert r_tech.execution_plan.route != "SQL_EXECUTION"

    # Genuine SQL metric query keeps SQL routing intact
    r_sql = Agent06Interface.plan_from_validated_query(_vq("How many employees are currently active?", req_id="REQ-A6-SQL"))
    assert r_sql.classification.intent == IntentType.STRUCTURED_DATA_QUERY


def test_agent07_unnamed_comparison_and_followup_resolution() -> None:
    vq_cmp = _vq("Compare the technologies used in two connected projects.", req_id="REQ-A7-CMP")
    route_cmp = Agent06Interface.plan_from_validated_query(vq_cmp)
    plan_cmp = Agent07Interface.transform_from_upstream(
        validated_query=vq_cmp,
        routing_plan=route_cmp,
        conversation_messages=[],
    )
    assert plan_cmp.status == "COMPLETED"
    sub_texts = [t.query_text.lower() for t in (plan_cmp.queries or [])]
    assert not any("project a" in s or "project b" in s or "first identified" in s for s in sub_texts)

    # Follow-up resolves pronoun/demonstrative to CXO OS from conversation history
    vq_fu = _vq("How many of those technologies are backend technologies?", req_id="REQ-A7-FU")
    route_fu = Agent06Interface.plan_from_validated_query(vq_fu)
    plan_fu = Agent07Interface.transform_from_upstream(
        validated_query=vq_fu,
        routing_plan=route_fu,
        conversation_messages=[
            {"role": "user", "content": "What is the technical stack of CXO OS?"},
            {"role": "assistant", "content": "CXO OS uses React.js, Node.js, Express.js, MySQL, and LLM APIs."},
        ],
    )
    assert plan_fu.status == "COMPLETED"
    assert "cxo os" in (plan_fu.resolved_query or "").lower()


def test_agent12_multi_project_comparison_and_counting_evidence_selection() -> None:
    svc = EvidenceEvaluationService()
    a12_req = Agent12EvaluateRequest(
        request_id="REQ-A12-CMP",
        tenant_id="tenant_a",
        original_query="Compare the technologies used in two connected projects.",
        query_decomposition=[
            DecompositionComponentInput(
                component_id="COMP-1",
                question_text="What projects, applications, or systems are documented?",
            ),
            DecompositionComponentInput(
                component_id="COMP-2",
                question_text="What technologies, frameworks, databases, APIs, and skills are documented for each project?",
            ),
        ],
        retrieved_evidence=[
            EvidenceItemInput(
                chunk_id="chk_mi",
                document_id="doc_resume",
                tenant_id="tenant_a",
                chunk_text=MEETING_CHUNK,
                retrieval_score=0.72,
                reranking_score=0.04,
                retrieval_source="dense,sparse",
                retrieval_sources=["dense", "sparse"],
            ),
            EvidenceItemInput(
                chunk_id="chk_cxo",
                document_id="doc_resume",
                tenant_id="tenant_a",
                chunk_text=CXO_CHUNK,
                retrieval_score=0.71,
                reranking_score=0.03,
                retrieval_source="dense,sparse",
                retrieval_sources=["dense", "sparse"],
            ),
        ],
    )
    res = svc.evaluate(a12_req)
    assert res.decision in {EvaluationDecision.PASS_TO_GENERATION, EvaluationDecision.PARTIAL_GENERATION}
    selected_ids = {ev.chunk_id for ev in res.selected_evidence}
    assert {"chk_mi", "chk_cxo"}.issubset(selected_ids)


def _offline_factory() -> ProviderFactory:
    f = ProviderFactory()
    f._default_instances.clear()
    return f


def test_all_five_queries_grounded_generation_and_verification() -> None:
    offline_svc = GroundedGenerationService(factory=_offline_factory(), persist_to_db=False)
    ev_both = [("chk_cxo", CXO_CHUNK), ("chk_mi", MEETING_CHUNK)]

    queries_and_expected = [
        ("How many skills are used in CXO OS?", ["chk_cxo"], ("5", "React.js")),
        ("List all technologies used in CXO OS.", ["chk_cxo"], ("React.js", "MySQL")),
        ("What is the technical stack of CXO OS?", ["chk_cxo"], ("React.js", "Express.js")),
        ("How many of those technologies are backend technologies?", ["chk_cxo"], ("4", "Node.js")),
        ("Compare the technologies used in two connected projects.", ["chk_cxo", "chk_mi"], ("Meeting Intelligence", "CXO OS")),
    ]

    for query, needed_cids, expected_tokens in queries_and_expected:
        chunk_pairs = [pair for pair in ev_both if pair[0] in needed_cids]
        effective_q = (
            "How many of CXO OS's technologies are backend technologies?"
            if query.startswith("How many of those")
            else query
        )
        req = _make_gen_req(effective_q, chunks=chunk_pairs)
        gen_resp = asyncio.run(offline_svc.generate(req, verified_tenant_id="tenant_a"))
        assert gen_resp.status in {GenerationStatus.ANSWERED, GenerationStatus.PARTIALLY_ANSWERED}, f"{query}: {gen_resp}"
        for tok in expected_tokens:
            assert tok in gen_resp.answer, f"Missing '{tok}' in answer for '{query}': {gen_resp.answer}"

        fb_items = [
            {"chunk_id": cid, "document_id": "doc_resume", "text": txt}
            for cid, txt in chunk_pairs
        ]
        a15_rep = Agent15Interface.verify_from_upstream(
            request_id=f"REQ-A15-{abs(hash(query)) % 10000}",
            tenant_id="tenant_a",
            query=effective_q,
            agent14_response=gen_resp,
            fallback_evidence_items=fb_items,
            require_citations=True,
        )
        assert a15_rep.overall_status in {
            OverallVerificationStatus.VERIFIED,
            OverallVerificationStatus.VERIFIED_WITH_CAVEATS,
        }, f"Agent 15 rejected '{query}': {a15_rep}"


def test_agent14_counting_guard_repairs_uncounted_backend_llm_output() -> None:
    leaky_reply = (
        '{"answer": "CXO OS uses React.js, Node.js, Express.js, MySQL, and LLM APIs [chk_cxo].", '
        '"status": "ANSWERED", '
        '"claims": [{"claim_id": "CLM-001", "text": "CXO OS uses React.js, Node.js, Express.js, MySQL, and LLM APIs.", "citations": ["chk_cxo"]}], '
        '"limitations": []}'
    )
    factory = ProviderFactory()
    factory.register_provider("gemini", _StubLLM(leaky_reply))
    svc = GroundedGenerationService(factory=factory, persist_to_db=False)
    req = _make_gen_req(
        "How many backend technologies are used in CXO OS?",
        chunks=[("chk_cxo", CXO_CHUNK)],
    )
    res = asyncio.run(svc.generate(req, verified_tenant_id="tenant_a"))
    assert "4" in res.answer
    assert "Node.js" in res.answer
    assert "React.js" not in res.answer


def test_enumeration_count_positive_and_negative_verification_plus_tenant_isolation() -> None:
    good_claim = "The evidence lists a total of 5 skills associated with CXO OS: React.js, Node.js, Express.js, MySQL, and LLM APIs."
    ok, _ = NumericalValidator.validate_claim(claim_text=good_claim, evidence_texts=[CXO_CHUNK])
    assert ok is True

    from agents.agent_15_claim_verification.app.api.schemas.request import EvidenceChunkInput

    ev_in = [EvidenceChunkInput(chunk_id="chk_cxo", document_id="doc_resume", tenant_id="tenant_a", text=CXO_CHUNK)]
    num_res = NumericalVerifier().verify(claim_id="CLM-1", claim_text=good_claim, evidence_texts=[CXO_CHUNK])
    assert num_res.passed is True
    assert num_res.derived_operation == "count_items"

    nli_res = NliVerifier(enable_hf_model=False).verify(claim_text=good_claim, evidence_items=ev_in)
    assert nli_res.label != NliLabel.CONTRADICTION

    # Negative ungrounded hallucinated count must be rejected
    bad_claim = "CXO OS uses 12 skills across its modules."
    bad_ok, _ = NumericalValidator.validate_claim(claim_text=bad_claim, evidence_texts=[CXO_CHUNK])
    assert bad_ok is False
    bad_num = NumericalVerifier().verify(claim_id="CLM-2", claim_text=bad_claim, evidence_texts=[CXO_CHUNK])
    assert bad_num.passed is False

    # Cross-tenant isolation must block
    svc = GroundedGenerationService(factory=_offline_factory(), persist_to_db=False)
    cross_req = _make_gen_req("How many skills are used in CXO OS?", chunks=[("chk_cxo", CXO_CHUNK)], tenant_id="tenant_b")
    sec_res = asyncio.run(svc.generate(cross_req, verified_tenant_id="tenant_a"))
    assert sec_res.status == GenerationStatus.SECURITY_BLOCKED
