"""Unit tests covering every Analyzer, Transformer, Planner, Validator, Budget & Utility in Agent 7."""
from agents.agent_07_query_transformation_decomposition.app.analyzers.ambiguity_detector import AmbiguityDetector
from agents.agent_07_query_transformation_decomposition.app.analyzers.complexity_analyzer import ComplexityAnalyzer
from agents.agent_07_query_transformation_decomposition.app.analyzers.entity_extractor import QueryEntityExtractor
from agents.agent_07_query_transformation_decomposition.app.analyzers.intent_analyzer import IntentAnalyzer
from agents.agent_07_query_transformation_decomposition.app.analyzers.keyword_extractor import QueryKeywordExtractor
from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    LifecycleStatus,
    QueryComplexityLevel,
    QueryIntentLabel,
    TechniqueState,
    TransformationMethod,
    TransformedQueryType,
)
from agents.agent_07_query_transformation_decomposition.app.planners.multi_hop_planner import MultiHopPlanner
from agents.agent_07_query_transformation_decomposition.app.planners.query_budget_manager import QueryBudgetManager
from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    Agent7TransformRequest,
    ClassificationMetadataInput,
    ConversationContextInput,
    ConversationMessageItem,
    RetrievalPreferencesInput,
    TransformationConfigInput,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import TransformedQueryRecord
from agents.agent_07_query_transformation_decomposition.app.services.transformation_service import TransformationService
from agents.agent_07_query_transformation_decomposition.app.transformers.followup_resolver import FollowUpResolver
from agents.agent_07_query_transformation_decomposition.app.transformers.hyde_generator import HyDEGenerator
from agents.agent_07_query_transformation_decomposition.app.transformers.query_decomposer import QuestionDecomposer
from agents.agent_07_query_transformation_decomposition.app.transformers.query_expander import QueryExpander
from agents.agent_07_query_transformation_decomposition.app.transformers.query_rewriter import QueryRewriter
from agents.agent_07_query_transformation_decomposition.app.validators.constraint_validator import ConstraintValidator
from agents.agent_07_query_transformation_decomposition.app.validators.deduplication import QueryDeduplicator


def test_analyzers_intent_entity_keyword_ambiguity(deterministic_llm):
    q = "Can EMP-402 in HR take $500 travel reimbursement without receipts under DOC-2025-POL in 2025?"
    intent_res = IntentAnalyzer(llm_service=deterministic_llm).analyze(q)
    assert QueryIntentLabel.CONDITIONAL in {l.label for l in intent_res.labels} or intent_res.primary_intent in {
        QueryIntentLabel.NUMERICAL, QueryIntentLabel.FACTUAL, QueryIntentLabel.CONDITIONAL
    }

    entities = QueryEntityExtractor().extract(q)
    etypes = {e.entity_type: e.original_value for e in entities}
    assert etypes["EMPLOYEE_ID"] == "EMP-402"
    assert etypes["DOCUMENT_ID"] == "DOC-2025-POL"
    assert etypes["DATE"] == "2025"
    assert "$500" in etypes["MONETARY_VALUE"]

    kw = QueryKeywordExtractor.extract("Employee leave policy and PTO carry-forward")
    assert kw.exact_keywords
    assert "leave" in kw.domain_terms or "pto" in kw.domain_terms
    assert "PTO" in kw.acronyms

    amb = AmbiguityDetector.detect(
        query="What about it?",
        entities=[],
        conversation_context=ConversationContextInput(),
    )
    assert amb.is_ambiguous is True
    assert amb.ambiguity_level == "high"
    assert len(amb.clarification_questions) >= 1


def test_rewriter_expander_and_constraint_preservation(deterministic_llm):
    rw = QueryRewriter(llm_service=deterministic_llm).rewrite(
        request_id="R1",
        parent_query_id="Q-R1-ORIG",
        original_query_id="Q-R1-ORIG",
        resolved_query="How many leaves can I take?",
        domain="HR",
    )
    assert rw is not None
    assert "leave" in rw.query_text.lower()
    assert rw.transformation_method == TransformationMethod.REWRITTEN

    ex = QueryExpander(llm_service=deterministic_llm).expand(
        request_id="R1",
        parent_query_id="Q-R1-ORIG",
        original_query_id="Q-R1-ORIG",
        query_text="Employee leave policy",
        domain="HR",
    )
    assert ex is not None
    assert "paid time off" in ex.query_text.lower()

    # Constraint validator catches dropped negation & dropped ID
    ents = QueryEntityExtractor().extract("Cannot apply DOC-77 for contract employees in 2025")
    cons = ConstraintValidator.extract_constraints("Cannot apply DOC-77 for contract employees in 2025", ents)
    ok_bad, reasons = ConstraintValidator.validate_single(
        transformed_text="Apply for employees",
        constraints=cons,
        is_atomic_subquery=False,
    )
    assert ok_bad is False
    assert any("negation" in r.lower() for r in reasons)
    assert any("DOC-77" in r for r in reasons)


def test_question_decomposer_cartesian_and_hyde_embedding(deterministic_llm):
    q = "Compare permanent and contract employee leave eligibility, annual limits, and carry-forward rules."
    subs = QuestionDecomposer(llm_service=deterministic_llm).decompose(
        request_id="R2",
        parent_query_id="Q-R2-ORIG",
        original_query_id="Q-R2-ORIG",
        query_text=q,
        max_subquestions=8,
    )
    assert len(subs) == 6
    combined = " ".join(s.query_text.lower() for s in subs)
    assert "permanent" in combined and "contract" in combined
    assert "eligibility" in combined and "limits" in combined and "carry-forward" in combined

    hyde_records, calls = HyDEGenerator(llm_service=deterministic_llm).generate(
        request_id="R2",
        parent_query_id="Q-R2-ORIG",
        original_query_id="Q-R2-ORIG",
        query_text="What is our leave policy?",
        domain="HR",
        max_passages=1,
    )
    assert calls == 1
    assert len(hyde_records) == 1
    hp = hyde_records[0]
    assert hp.is_hypothetical is True
    assert hp.authoritative_evidence is False
    assert hp.embedding_computed is True
    assert hp.embedding_dimension == 384
    assert len(hp.embedding_vector) == 384


def test_followup_resolver_and_multihop_dag(deterministic_llm):
    ctx = ConversationContextInput(
        active_topic="leave policy",
        relevant_messages=[ConversationMessageItem(role="user", content="What is the leave policy for permanent employees?")],
    )
    fu = FollowUpResolver(llm_service=deterministic_llm).resolve(
        original_query="What about contractors?",
        context=ctx,
    )
    assert fu.was_follow_up is True
    assert "contractor" in fu.resolved_query.lower()

    hop_q = "Identify the department manager and determine whether they can approve leave requests exceeding 10 days."
    ents = QueryEntityExtractor().extract(hop_q)
    hop_plan, hop_recs = MultiHopPlanner(llm_service=deterministic_llm).plan(
        request_id="R3",
        parent_query_id="Q-R3-ORIG",
        original_query_id="Q-R3-ORIG",
        query_text=hop_q,
        entities=ents,
    )
    assert hop_plan.required is True
    assert hop_plan.dag_valid is True
    assert hop_plan.cycle_detected is False
    assert len(hop_plan.steps) == 4
    assert len(hop_plan.execution_waves) >= 3
    assert len(hop_recs) == 4


def test_strategy_routing_metadata_skip_hyde_and_budget_cap(deterministic_llm):
    req = Agent7TransformRequest(
        request_id="REQ-ROUTE-1",
        tenant_id="TENANT-A",
        user_id="USER-101",
        conversation_id="CONV-101",
        original_query="What controls protect remote workers?",
        classification_metadata=ClassificationMetadataInput(
            intent="information_retrieval",
            complexity="compound",
            decomposition_required=False,
            rag_fusion_required=True,
        ),
        retrieval_preferences=RetrievalPreferencesInput(
            mode="Hybrid",
            top_k=10,
            hyde_eligible=False,
            knowledge_base_ids=["KB-TECH-001"],
        ),
        transformation_config=TransformationConfigInput(max_generated_queries=3),
    )
    resp = TransformationService(llm_service=deterministic_llm).transform(req)
    assert resp.execution_plan.strategy_routing.decomposition.state == TechniqueState.SKIPPED
    assert resp.execution_plan.strategy_routing.hyde.state == TechniqueState.SKIPPED
    assert resp.execution_plan.rag_fusion_ready is True
    assert resp.hyde_passages == []
    assert resp.queries[0].transformation_method == TransformationMethod.ORIGINAL
    assert resp.queries[0].retrieval_enabled is True
    assert resp.budget.selected_query_count >= 2


def test_type_aware_dedup_keeps_dense_vs_sparse():
    q_dense = TransformedQueryRecord(
        query_id="Q1", original_query_id="O1", parent_query_id="O1",
        query_text="leave policy", transformation_method=TransformationMethod.MULTI_QUERY,
        query_type=TransformedQueryType.SEMANTIC_DENSE,
    )
    q_sparse = TransformedQueryRecord(
        query_id="Q2", original_query_id="O1", parent_query_id="O1",
        query_text="leave policy", transformation_method=TransformationMethod.EXPANDED,
        query_type=TransformedQueryType.LEXICAL_SPARSE,
    )
    q_dup = TransformedQueryRecord(
        query_id="Q3", original_query_id="O1", parent_query_id="O1",
        query_text="Leave Policy!", transformation_method=TransformationMethod.MULTI_QUERY,
        query_type=TransformedQueryType.SEMANTIC_DENSE,
    )
    kept, removed = QueryDeduplicator.deduplicate([q_dense, q_sparse, q_dup])
    assert len(kept) == 2
    assert removed == 1
