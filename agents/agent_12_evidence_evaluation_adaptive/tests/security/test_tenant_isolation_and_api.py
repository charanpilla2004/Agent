"""Security & API Integration Tests: Cross-Tenant Block, Fail-Closed Auth, Health & Evaluations Endpoint."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_12_evidence_evaluation_adaptive.app.api.health import router as health_router
from agents.agent_12_evidence_evaluation_adaptive.app.api.routes import get_evaluation_service, router as eval_router
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import (
    Agent12EvaluateRequest,
    EvidenceItemInput,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import AgentStatus, EvaluationDecision
from agents.agent_12_evidence_evaluation_adaptive.app.services.evaluation_service import EvidenceEvaluationService


def test_cross_tenant_evidence_triggers_security_block():
    svc = EvidenceEvaluationService(persist_to_db=False)
    req = Agent12EvaluateRequest(
        request_id="REQ-SEC-1",
        tenant_id="TENANT-A",
        original_query="What is our revenue target?",
        retrieved_evidence=[
            EvidenceItemInput(
                chunk_id="C-LEAK",
                document_id="DOC-B-SECRET",
                tenant_id="TENANT-B",
                chunk_text="Confidential TENANT-B revenue target is $50M.",
                reranking_score=0.95,
            )
        ],
    )
    resp = svc.evaluate(req, verified_tenant_id="TENANT-A")
    assert resp.status == AgentStatus.SECURITY_BLOCKED
    assert resp.decision == EvaluationDecision.REJECT_UNAUTHORIZED
    assert "SECURITY_TENANT_MISMATCH" in resp.sufficiency.hard_gates_triggered
    assert resp.selected_evidence == []
    assert resp.abstention.abstain is True
    assert resp.abstention.partial_allowed is False


def test_api_endpoints_auth_and_persistence(isolated_db_session):
    app = FastAPI()
    app.include_router(health_router, prefix="/api/v1")
    app.include_router(eval_router, prefix="/api/v1")

    test_identity = AuthenticatedIdentity(
        user_id="USER-API-1",
        username="alice",
        tenant_id="TENANT-API",
        role="user",
    )
    app.dependency_overrides[require_authenticated_identity] = lambda: test_identity
    app.dependency_overrides[get_sync_db] = lambda: isolated_db_session
    app.dependency_overrides[get_evaluation_service] = lambda: EvidenceEvaluationService(persist_to_db=False)

    client = TestClient(app)

    h = client.get("/api/v1/agent-12/health")
    assert h.status_code == 200
    assert h.json()["agent_id"] == "agent_12_evidence_evaluation_adaptive"

    # Cross-tenant payload rejected with 403
    bad = client.post(
        "/api/v1/agent-12/evaluate",
        json={
            "request_id": "REQ-API-BAD",
            "tenant_id": "OTHER-TENANT",
            "original_query": "What is our leave policy?",
            "retrieved_evidence": [],
        },
    )
    assert bad.status_code == 403

    # Matching tenant succeeds
    ok = client.post(
        "/api/v1/agent-12/evaluate",
        json={
            "request_id": "REQ-API-OK",
            "tenant_id": "TENANT-API",
            "original_query": "What is our leave policy?",
            "retrieved_evidence": [
                {
                    "chunk_id": "C-API-1",
                    "document_id": "DOC-API-1",
                    "tenant_id": "TENANT-API",
                    "chunk_text": "Our leave policy gives 20 annual leave days per year.",
                    "reranking_score": 0.90,
                    "document_type": "OFFICIAL_POLICY",
                    "approval_status": "APPROVED",
                }
            ],
        },
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["decision"] == "PASS_TO_GENERATION"

    # Evaluation audit lookup succeeds
    rec_resp = client.get("/api/v1/agent-12/evaluations/REQ-API-OK")
    assert rec_resp.status_code == 200
    assert rec_resp.json()["tenant_id"] == "TENANT-API"
