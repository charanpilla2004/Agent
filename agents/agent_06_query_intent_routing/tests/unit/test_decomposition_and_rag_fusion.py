"""Unit tests for Query Decomposition, Dependency DAG, RAG-Fusion, Complexity & Strategy Selection."""
from agents.agent_06_query_intent_routing.app.complexity.complexity_analyzer import ComplexityAnalyzer
from agents.agent_06_query_intent_routing.app.decomposition.dependency_builder import DependencyBuilder
from agents.agent_06_query_intent_routing.app.decomposition.decomposition_validator import DecompositionValidator
from agents.agent_06_query_intent_routing.app.decomposition.query_decomposer import QueryDecomposer
from agents.agent_06_query_intent_routing.app.rag_fusion.fusion_plan_builder import FusionPlanBuilder
from agents.agent_06_query_intent_routing.app.retrieval_strategy.strategy_selector import StrategySelector
from agents.agent_06_query_intent_routing.app.schemas.decomposition import SubQuery
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.schemas.routing import ComplexityLevel, RetrievalStrategy
from agents.agent_06_query_intent_routing.app.services.classification_service import ClassificationService


def _sec_ctx() -> AuthenticatedContext:
    return AuthenticatedContext(tenant_id="TENANT-A", user_id="USER-A", user_roles=("employee",))


def test_simple_query_not_decomposed_and_direct_retrieval(offline_llm):
    sec = _sec_ctx()
    cls = ClassificationService(llm_client=offline_llm).classify_all(query="What is our leave policy?", history=[])
    decomp = QueryDecomposer(llm_client=offline_llm).decompose(
        request_id="REQ-1",
        query="What is our leave policy?",
        security_context=sec,
        intent_res=cls["intent_details"],
        domain_res=cls["domain_details"],
        db_req=cls["database_requirement_details"],
        api_req=cls["api_requirement_details"],
        multi_doc_req=cls["multi_document_details"],
        conv_signal=cls["conversation_signal"],
    )
    assert decomp.decomposition_required is False
    assert decomp.sub_queries == []

    fusion = FusionPlanBuilder(llm_client=offline_llm).build_plan(
        query="What is our leave policy?",
        security_context=sec,
        intent_res=cls["intent_details"],
        query_type_res=cls["query_type_details"],
        domain_res=cls["domain_details"],
        retrieval_req=cls["retrieval_requirement_details"],
        decomp_res=decomp,
    )
    assert fusion.rag_fusion_required is False

    comp = ComplexityAnalyzer.analyze(
        query="What is our leave policy?",
        intent_res=cls["intent_details"],
        domain_res=cls["domain_details"],
        retrieval_req=cls["retrieval_requirement_details"],
        db_req=cls["database_requirement_details"],
        api_req=cls["api_requirement_details"],
        multi_doc_req=cls["multi_document_details"],
        decomp_res=decomp,
        fusion_plan=fusion,
    )
    strat = StrategySelector.select(
        intent_res=cls["intent_details"],
        query_type_res=cls["query_type_details"],
        domain_res=cls["domain_details"],
        retrieval_req=cls["retrieval_requirement_details"],
        multi_doc_req=cls["multi_document_details"],
        complexity=comp,
        decomp_res=decomp,
        fusion_plan=fusion,
    )
    assert comp.level == ComplexityLevel.SIMPLE
    assert strat == RetrievalStrategy.DIRECT_RETRIEVAL


def test_comparison_query_decomposition_dag_and_dates_preserved(offline_llm):
    sec = _sec_ctx()
    q = "Compare our 2024 and 2025 leave policies and explain the major changes."
    cls = ClassificationService(llm_client=offline_llm).classify_all(query=q, history=[])
    decomp = QueryDecomposer(llm_client=offline_llm).decompose(
        request_id="REQ-COMP",
        query=q,
        security_context=sec,
        intent_res=cls["intent_details"],
        domain_res=cls["domain_details"],
        db_req=cls["database_requirement_details"],
        api_req=cls["api_requirement_details"],
        multi_doc_req=cls["multi_document_details"],
        conv_signal=cls["conversation_signal"],
    )
    assert decomp.decomposition_required is True
    assert decomp.validation_passed is True
    assert len(decomp.sub_queries) == 3
    # Wave 1: SQ-001 (2024) & SQ-002 (2025) run in parallel; Wave 2: SQ-003 comparison depends on both
    assert len(decomp.execution_waves) == 2
    assert set(decomp.execution_waves[0]) == {"SQ-001", "SQ-002"}
    assert decomp.execution_waves[1] == ["SQ-003"]
    combined = " ".join(sq.sub_query for sq in decomp.sub_queries)
    assert "2024" in combined and "2025" in combined
    assert all(sq.tenant_id == "TENANT-A" and sq.user_id == "USER-A" for sq in decomp.sub_queries)


def test_multi_topic_decomposition(offline_llm):
    sec = _sec_ctx()
    q = "Explain recruitment, onboarding, and employee retention policies."
    cls = ClassificationService(llm_client=offline_llm).classify_all(query=q, history=[])
    decomp = QueryDecomposer(llm_client=offline_llm).decompose(
        request_id="REQ-MULTI",
        query=q,
        security_context=sec,
        intent_res=cls["intent_details"],
        domain_res=cls["domain_details"],
        db_req=cls["database_requirement_details"],
        api_req=cls["api_requirement_details"],
        multi_doc_req=cls["multi_document_details"],
        conv_signal=cls["conversation_signal"],
    )
    assert decomp.decomposition_required is True
    assert len(decomp.sub_queries) == 3


def test_cyclic_dependency_rejected_and_duplicates_removed():
    sec = _sec_ctx()
    cyclic_subs = [
        SubQuery(sub_query_id="SQ-001", original_query_id="R1", sub_query="Check 2024 leave policy", dependencies=["SQ-002"], tenant_id="TENANT-A", user_id="USER-A"),
        SubQuery(sub_query_id="SQ-002", original_query_id="R1", sub_query="Check 2025 leave policy", dependencies=["SQ-001"], tenant_id="TENANT-A", user_id="USER-A"),
        SubQuery(sub_query_id="SQ-003", original_query_id="R1", sub_query="Check 2025 leave policy", dependencies=[], tenant_id="TENANT-A", user_id="USER-A"),
    ]
    deduped, waves, errors = DecompositionValidator.validate(
        original_query="Compare 2024 and 2025 leave policies",
        sub_queries=cyclic_subs,
        security_context=sec,
    )
    assert len(deduped) == 2  # duplicate SQ-003 removed
    assert any("Cyclic" in e for e in errors)
    assert waves == []


def test_rag_fusion_generates_diverse_queries_and_skips_greetings_and_sql(offline_llm):
    sec = _sec_ctx()
    # Eligible terminology query -> RAG_FUSION
    q = "What controls protect remote employees working outside the office?"
    cls = ClassificationService(llm_client=offline_llm).classify_all(query=q, history=[])
    decomp = QueryDecomposer(llm_client=offline_llm).decompose(
        request_id="REQ-RF",
        query=q,
        security_context=sec,
        intent_res=cls["intent_details"],
        domain_res=cls["domain_details"],
        db_req=cls["database_requirement_details"],
        api_req=cls["api_requirement_details"],
        multi_doc_req=cls["multi_document_details"],
        conv_signal=cls["conversation_signal"],
    )
    plan = FusionPlanBuilder(llm_client=offline_llm).build_plan(
        query=q,
        security_context=sec,
        intent_res=cls["intent_details"],
        query_type_res=cls["query_type_details"],
        domain_res=cls["domain_details"],
        retrieval_req=cls["retrieval_requirement_details"],
        decomp_res=decomp,
    )
    assert plan.rag_fusion_required is True
    assert plan.original_query_included is True
    assert 2 <= len(plan.generated_search_queries) <= 5
    texts = [gq.query_text.lower() for gq in plan.generated_search_queries]
    assert len(texts) == len(set(texts))  # No duplicate search queries

    # Greeting skipped
    cls_greet = ClassificationService(llm_client=offline_llm).classify_all(query="Hi", history=[])
    plan_greet = FusionPlanBuilder(llm_client=offline_llm).build_plan(
        query="Hi",
        security_context=sec,
        intent_res=cls_greet["intent_details"],
        query_type_res=cls_greet["query_type_details"],
        domain_res=cls_greet["domain_details"],
        retrieval_req=cls_greet["retrieval_requirement_details"],
        decomp_res=decomp.model_copy(update={"decomposition_required": False, "sub_queries": []}),
    )
    assert plan_greet.rag_fusion_required is False

    # Pure SQL skipped
    cls_sql = ClassificationService(llm_client=offline_llm).classify_all(query="How many employees are currently active?", history=[])
    plan_sql = FusionPlanBuilder(llm_client=offline_llm).build_plan(
        query="How many employees are currently active?",
        security_context=sec,
        intent_res=cls_sql["intent_details"],
        query_type_res=cls_sql["query_type_details"],
        domain_res=cls_sql["domain_details"],
        retrieval_req=cls_sql["retrieval_requirement_details"],
        decomp_res=decomp.model_copy(update={"decomposition_required": False, "sub_queries": []}),
    )
    assert plan_sql.rag_fusion_required is False


def test_rag_fusion_llm_error_falls_back_safely():
    class CrashingLLM:
        is_available = True
        def generate_json(self, **kwargs):
            raise RuntimeError("Simulated LLM outage")

    sec = _sec_ctx()
    q = "What controls protect remote employees?"
    cls = ClassificationService(llm_client=None).classify_all(query=q, history=[])
    decomp = QueryDecomposer().decompose(
        request_id="REQ-FB",
        query=q,
        security_context=sec,
        intent_res=cls["intent_details"],
        domain_res=cls["domain_details"],
        db_req=cls["database_requirement_details"],
        api_req=cls["api_requirement_details"],
        multi_doc_req=cls["multi_document_details"],
        conv_signal=cls["conversation_signal"],
    )
    plan = FusionPlanBuilder(llm_client=CrashingLLM()).build_plan(
        query=q,
        security_context=sec,
        intent_res=cls["intent_details"],
        query_type_res=cls["query_type_details"],
        domain_res=cls["domain_details"],
        retrieval_req=cls["retrieval_requirement_details"],
        decomp_res=decomp,
    )
    assert plan.fallback_applied is True
    assert plan.original_query_included is True
    assert len(plan.generated_search_queries) >= 1
