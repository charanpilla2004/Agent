"""Edge-case tests for Agent 7 validation, fallbacks, cyclic DAGs, and budget limits."""
import pytest
from pydantic import ValidationError

from agents.agent_07_query_transformation_decomposition.app.planners.dependency_builder import (
    TransformationDependencyBuilder,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    Agent7TransformRequest,
    RetrievalPreferencesInput,
    TransformationConfigInput,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    TransformedQueryRecord,
)
from agents.agent_07_query_transformation_decomposition.app.services.llm_service import Agent7LLMService
from agents.agent_07_query_transformation_decomposition.app.services.transformation_service import (
    TransformationService,
)
from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    TransformationMethod,
    TransformedQueryType,
)


def test_rejects_blank_oversized_and_invalid_retrieval_mode():
    with pytest.raises(ValidationError):
        Agent7TransformRequest(
            request_id="R1", tenant_id="T1", user_id="U1", conversation_id="C1",
            original_query="   \n\t ",
        )
    with pytest.raises(ValidationError):
        Agent7TransformRequest(
            request_id="R2", tenant_id="T1", user_id="U1", conversation_id="C1",
            original_query="x" * 9000,
        )
    with pytest.raises(ValidationError):
        RetrievalPreferencesInput(mode="ArbitrarySQL")


def test_hyde_embedder_failure_and_llm_timeout_fallback():
    class CrashingClient:
        is_configured = True
        default_model = "mock-timeout"
        def generate_content(self, **kwargs):
            raise TimeoutError("LLM timed out")

    class BrokenEmbedder:
        def embed_text(self, *args, **kwargs):
            raise RuntimeError("Embedding model unavailable")

    req = Agent7TransformRequest(
        request_id="REQ-EDGE-FB",
        tenant_id="TENANT-A",
        user_id="USER-101",
        conversation_id="CONV-101",
        original_query="What is DOC-2025-HR leave entitlement for at least 15 days in 2025?",
        retrieval_preferences=RetrievalPreferencesInput(mode="Hybrid", hyde_eligible=True),
    )
    svc = TransformationService(
        llm_service=Agent7LLMService(llm_client=CrashingClient(), enabled=True),
        embedder=BrokenEmbedder(),
    )
    resp = svc.transform(req)
    assert resp.original_query == req.original_query
    assert resp.hyde_passages == []
    assert any(q.transformation_method == TransformationMethod.ORIGINAL and q.retrieval_enabled for q in resp.queries)
    assert any("HyDE" in e for e in resp.errors)


def test_cyclic_multihop_dag_rejected_and_budget_exhaustion_preserves_original(deterministic_llm):
    cyclic_qs = [
        TransformedQueryRecord(
            query_id="Q1", original_query_id="O", parent_query_id="O", query_text="Step 1",
            transformation_method=TransformationMethod.MULTI_HOP, query_type=TransformedQueryType.HOP_STEP,
            dependencies=["Q2"],
        ),
        TransformedQueryRecord(
            query_id="Q2", original_query_id="O", parent_query_id="O", query_text="Step 2",
            transformation_method=TransformationMethod.MULTI_HOP, query_type=TransformedQueryType.HOP_STEP,
            dependencies=["Q1"],
        ),
    ]
    waves, _, dag_valid, cycle_detected, _ = TransformationDependencyBuilder.build_waves(queries=cyclic_qs)
    assert dag_valid is False
    assert cycle_detected is True
    assert waves == []

    # Tight budget (max_generated_queries=1) still keeps original query retrieval-enabled
    req = Agent7TransformRequest(
        request_id="REQ-BUDGET-1",
        tenant_id="TENANT-A",
        user_id="USER-101",
        conversation_id="CONV-101",
        original_query="What is our permanant leavs eligiblity in 2025?",
        transformation_config=TransformationConfigInput(max_generated_queries=1),
    )
    resp = TransformationService(llm_service=deterministic_llm).transform(req)
    orig = next(q for q in resp.queries if q.transformation_method == TransformationMethod.ORIGINAL)
    assert orig.retrieval_enabled is True
    assert resp.budget.selected_query_count >= 1
