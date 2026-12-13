"""Integration tests: Agent 5 -> Agent 6 -> Agent 7 -> DB Persistence -> FastAPI API -> Orchestrator."""
from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient

from agents.agent_05_query_intake_validation.app.middleware.authentication import get_sync_db
from agents.agent_05_query_intake_validation.app.schemas.validated_query import (
    ValidatedQuery,
    ValidatedQueryMetadata,
)
from agents.agent_06_query_intent_routing.interface import Agent06Interface
from agents.agent_07_query_transformation_decomposition.interface import Agent07Interface
from backend.main import app as gateway_app
from backend.security.auth_service import create_access_token
from multi_agent_rag.services.agent_01_document_ingestion.app.core.chat_orchestrator import (
    ChatOrchestrator,
)


def _token(uid: str, tid: str, role: str) -> str:
    return create_access_token({"sub": uid, "tenant_id": tid, "role": role, "username": uid}, expires_delta=timedelta(minutes=20))


def test_agent5_agent6_agent7_and_orchestrator_end_to_end(agent7_db, deterministic_llm):
    q = "Compare permanent and contract employee leave policies for 2025."
    vq = ValidatedQuery(
        request_id="REQ-PIPE-1",
        trace_id="a" * 32,
        traceparent=f"00-{'a'*32}-{'b'*16}-01",
        tenant_id="TENANT-A",
        user_id="USER-101",
        user_role="employee",
        conversation_id="CONV-101",
        session_id="S1",
        original_query=q,
        normalized_query=q,
        language="en",
        language_name="English",
        language_status="SUPPORTED",
        received_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        metadata=ValidatedQueryMetadata(query_char_length=len(q), normalized_char_length=len(q), query_token_count=10),
    )
    with agent7_db() as sess:
        a6_plan = Agent06Interface.plan_from_validated_query(vq, db_session=sess)
        a7_plan = Agent07Interface.transform_from_upstream(
            validated_query=vq,
            routing_plan=a6_plan,
            db_session=sess,
            llm_service=deterministic_llm,
        )

    assert a7_plan.original_query == q
    assert a7_plan.status == "COMPLETED"
    assert a7_plan.execution_plan.rag_fusion_ready is True or len(a7_plan.queries) >= 2
    assert any(edge.parent_query_id == f"Q-{vq.request_id}-ORIG" for edge in a7_plan.query_relationships)

    # ChatOrchestrator consumes both Agent 6 & Agent 7 plans cleanly
    orch_out = ChatOrchestrator().process_chat(
        message=q,
        tenant_id="TENANT-A",
        execution_plan=a6_plan,
        transformation_plan=a7_plan,
    )
    agent_ids = [t["agent_id"] for t in orch_out["orchestration_trace"]]
    assert "agent_06_query_intent_routing" in agent_ids
    assert "agent_07_query_transformation_decomposition" in agent_ids


def test_agent7_api_transform_health_and_history(agent7_db):
    def override_db():
        db = agent7_db()
        try:
            yield db
        finally:
            db.close()

    gateway_app.dependency_overrides[get_sync_db] = override_db
    try:
        client = TestClient(gateway_app)
        h = client.get("/api/v1/agent-7/health")
        assert h.status_code == 200
        assert h.json()["agent"] == "Agent 7"

        m = client.get("/api/v1/agent-7/metrics")
        assert m.status_code == 200

        tok = _token("USER-101", "TENANT-A", "employee")
        resp = client.post(
            "/api/v1/agent-7/transform",
            headers={"Authorization": f"Bearer {tok}"},
            json={
                "request_id": "REQ-API-701",
                "tenant_id": "TENANT-A",
                "user_id": "USER-101",
                "conversation_id": "CONV-101",
                "original_query": "Compare leave policies for permanent and contract employees",
                "classification_metadata": {
                    "intent": "comparison",
                    "complexity": "complex",
                    "decomposition_required": True,
                    "rag_fusion_required": True,
                },
                "retrieval_preferences": {
                    "mode": "Hybrid",
                    "top_k": 10,
                    "hyde_eligible": True,
                    "knowledge_base_ids": ["KB-HR-001"],
                },
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["agent_name"] == "Agent 7"
        assert body["request_id"] == "REQ-API-701"
        assert body["budget"]["selected_query_count"] >= 2
        assert len(body["hyde_passages"]) == 1

        # Retrieve persisted lineage via status endpoint
        hist = client.get(
            "/api/v1/agent-7/requests/REQ-API-701",
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert hist.status_code == 200
        assert hist.json()["request_id"] == "REQ-API-701"
        assert hist.json()["query_count"] >= 2
    finally:
        gateway_app.dependency_overrides.clear()
