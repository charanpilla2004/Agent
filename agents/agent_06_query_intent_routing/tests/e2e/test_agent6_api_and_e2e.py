"""FastAPI API & End-to-End Orchestrator Integration Tests for Agent 06."""
from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient

from backend.main import app as gateway_app
from backend.security.auth_service import create_access_token
from agents.agent_06_query_intent_routing.app.api.dependencies import get_sync_db


def _make_token(user_id: str, tenant_id: str, role: str, username: str) -> str:
    return create_access_token(
        {
            "sub": user_id,
            "tenant_id": tenant_id,
            "role": role,
            "username": username,
            "email": f"{username}@example.com",
        },
        expires_delta=timedelta(minutes=30),
    )


def test_agent6_api_endpoints_health_metrics_route_decompose_fusion_and_tenant_guard(isolated_db):
    def override_db():
        db = isolated_db()
        try:
            yield db
        finally:
            db.close()

    gateway_app.dependency_overrides[get_sync_db] = override_db
    try:
        client = TestClient(gateway_app)

        # Public liveness & metrics
        h = client.get("/api/v1/agent-6/health")
        assert h.status_code == 200
        assert h.json()["status"] == "healthy"
        m = client.get("/api/v1/agent-6/metrics")
        assert m.status_code == 200

        token_a = _make_token("USER-A", "TENANT-A", "employee", "user_a")
        headers = {"Authorization": f"Bearer {token_a}"}

        # Route endpoint
        route_resp = client.post(
            "/api/v1/agent-6/route",
            headers=headers,
            json={
                "request_id": "REQ-API-1",
                "tenant_id": "TENANT-A",
                "user_id": "USER-A",
                "conversation_id": "CONV-1",
                "session_id": "SESSION-1",
                "query": "Compare our 2024 and 2025 leave policies and explain the major changes.",
                "user_roles": ["employee"],
            },
        )
        assert route_resp.status_code == 200
        body = route_resp.json()
        assert body["classification"]["intent"] == "COMPARISON"
        assert body["classification"]["domain"] == "HR"
        assert body["query_processing"]["decomposition_required"] is True
        assert body["query_processing"]["rag_fusion_required"] is True
        assert body["decision_status"] == "READY"
        assert "KB-HR-001" in body["execution_plan"]["knowledge_base_ids"]

        # Classify, Decompose & RAG-Fusion diagnostic endpoints
        cls_resp = client.post(
            "/api/v1/agent-6/classify",
            headers=headers,
            json={
                "request_id": "REQ-API-2",
                "tenant_id": "TENANT-A",
                "user_id": "USER-A",
                "conversation_id": "CONV-1",
                "session_id": "SESSION-1",
                "query": "Summarize our HR policy",
            },
        )
        assert cls_resp.status_code == 200
        assert cls_resp.json()["intent"]["intent"] == "SUMMARIZATION"

        dec_resp = client.post(
            "/api/v1/agent-6/decompose",
            headers=headers,
            json={
                "request_id": "REQ-API-3",
                "tenant_id": "TENANT-A",
                "user_id": "USER-A",
                "conversation_id": "CONV-1",
                "session_id": "SESSION-1",
                "query": "Explain recruitment, onboarding, and employee retention policies.",
            },
        )
        assert dec_resp.status_code == 200
        assert len(dec_resp.json()["sub_queries"]) == 3

        rf_resp = client.post(
            "/api/v1/agent-6/generate-search-queries",
            headers=headers,
            json={
                "request_id": "REQ-API-4",
                "tenant_id": "TENANT-A",
                "user_id": "USER-A",
                "conversation_id": "CONV-1",
                "session_id": "SESSION-1",
                "query": "What controls protect remote employees?",
            },
        )
        assert rf_resp.status_code == 200
        assert rf_resp.json()["rag_fusion_required"] is True
        assert len(rf_resp.json()["generated_search_queries"]) >= 2

        # Cross-tenant payload forgery MUST be rejected 403
        spoof_resp = client.post(
            "/api/v1/agent-6/route",
            headers=headers,
            json={
                "request_id": "REQ-SPOOF",
                "tenant_id": "TENANT-B",
                "user_id": "USER-A",
                "conversation_id": "CONV-1",
                "session_id": "SESSION-1",
                "query": "What is our leave policy?",
            },
        )
        assert spoof_resp.status_code == 403
    finally:
        gateway_app.dependency_overrides.clear()
