"""Integration tests for Agent 5 -> Agent 6 -> Metadata Registry, EventBus & LangGraph Routing."""
from datetime import datetime, timezone
import pytest

from agents.agent_05_query_intake_validation.app.schemas.validated_query import (
    ValidatedQuery,
    ValidatedQueryMetadata,
)
from agents.agent_06_query_intent_routing.app.registry.metadata_registry_client import (
    MetadataRegistryClient,
    register_registry_event_handlers,
)
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    DecisionStatus,
    RetrievalStrategy,
    RouteDecisionType,
)
from agents.agent_06_query_intent_routing.interface import Agent06Interface
from shared.events.event_bus import DomainEvent, EventBus


def _make_validated_query(query: str, tenant_id: str = "TENANT-A", user_id: str = "USER-A", role: str = "employee") -> ValidatedQuery:
    return ValidatedQuery(
        request_id="REQ-INT-101",
        trace_id="1" * 32,
        traceparent=f"00-{'1' * 32}-{'2' * 16}-01",
        tenant_id=tenant_id,
        user_id=user_id,
        user_role=role,
        conversation_id="CONV-101",
        session_id="SESSION-101",
        original_query=query,
        normalized_query=query,
        language="en",
        language_name="English",
        language_status="SUPPORTED",
        received_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        metadata=ValidatedQueryMetadata(
            query_char_length=len(query),
            normalized_char_length=len(query),
            query_token_count=max(1, len(query.split())),
            document_access_scope={"tenant_id": tenant_id, "user_id": user_id, "enforce_document_acl": True},
        ),
    )


def test_agent5_validated_query_to_agent6_comparison_decomposition_and_fusion(isolated_db, offline_llm):
    vq = _make_validated_query("Compare our 2024 and 2025 leave policies and explain the major changes.")
    with isolated_db() as sess:
        plan = Agent06Interface.plan_from_validated_query(vq, db_session=sess, llm_client=offline_llm)

    assert plan.classification.intent == "COMPARISON"
    assert plan.classification.query_type == "MULTI_DOCUMENT_QUERY"
    assert plan.classification.domain == "HR"
    assert plan.classification.subdomain == "LEAVE_MANAGEMENT"
    assert plan.requirements.document_retrieval is True
    assert plan.requirements.multiple_documents is True
    assert plan.query_processing.decomposition_required is True
    assert plan.query_processing.rag_fusion_required is True
    assert plan.query_processing.retrieval_strategy == RetrievalStrategy.DECOMPOSITION_WITH_RAG_FUSION
    assert plan.execution_plan.route == RouteDecisionType.DOCUMENT_RETRIEVAL
    assert "KB-HR-001" in plan.execution_plan.knowledge_base_ids
    assert plan.decision_status == DecisionStatus.READY
    assert "query_decomposition" in plan.node_trace
    assert "multi_query_generation" in plan.node_trace


def test_langgraph_conditional_skip_for_greeting(isolated_db, offline_llm):
    vq = _make_validated_query("Hi")
    with isolated_db() as sess:
        plan = Agent06Interface.plan_from_validated_query(vq, db_session=sess, llm_client=offline_llm)

    assert plan.classification.intent == "GREETING"
    assert plan.execution_plan.route == RouteDecisionType.GENERAL_CONVERSATION
    assert plan.query_processing.retrieval_strategy == RetrievalStrategy.NO_DOCUMENT_RETRIEVAL
    # Verify conditional branches avoided unnecessary decomposition & RAG-Fusion nodes
    assert "query_decomposition" not in plan.node_trace
    assert "multi_query_generation" not in plan.node_trace


@pytest.mark.anyio
async def test_event_bus_document_indexed_and_deleted_syncs_metadata_registry(isolated_db, offline_llm):
    bus = EventBus()
    with isolated_db() as sess:
        reg_client = MetadataRegistryClient(db_session=sess)
        register_registry_event_handlers(bus, reg_client)

        await bus.publish(
            DomainEvent(
                event_id="EVT-1",
                event_type="DOCUMENT_INDEXED",
                aggregate_id="DOC-NEW-LEGAL",
                tenant_id="TENANT-A",
                payload={
                    "knowledge_base_id": "KB-LEGAL-001",
                    "domain": "LEGAL",
                    "subdomain": "NDA",
                    "document_type": "CONTRACT",
                    "vector_collection": "tenant_a_documents",
                    "version": 1,
                    "file_name": "mutual_nda_2026.pdf",
                    "chunk_count": 9,
                },
            )
        )

        vq = _make_validated_query("Explain our mutual NDA governing law clause.")
        plan = Agent06Interface.plan_from_validated_query(vq, db_session=sess, llm_client=offline_llm)
        assert "KB-LEGAL-001" in plan.execution_plan.knowledge_base_ids
        assert "DOC-NEW-LEGAL" in plan.execution_plan.document_ids

        # Publish DOCUMENT_DELETED and confirm exclusion
        await bus.publish(
            DomainEvent(
                event_id="EVT-2",
                event_type="DOCUMENT_DELETED",
                aggregate_id="DOC-NEW-LEGAL",
                tenant_id="TENANT-A",
                payload={},
            )
        )
        plan_after = Agent06Interface.plan_from_validated_query(vq, db_session=sess, llm_client=offline_llm)
        assert "DOC-NEW-LEGAL" not in plan_after.execution_plan.document_ids
