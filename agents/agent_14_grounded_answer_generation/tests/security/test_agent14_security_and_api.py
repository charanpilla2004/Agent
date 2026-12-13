"""Security, Prompt-Injection, Output Safety, FastAPI Routes & SQLAlchemy Persistence Tests."""
import asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_14_grounded_answer_generation.app.api.dependencies import get_generation_service
from agents.agent_14_grounded_answer_generation.app.api.routes import router as agent14_router
from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
    GenerationConfigInput,
)
from agents.agent_14_grounded_answer_generation.app.models.response_models import GenerationStatus
from agents.agent_14_grounded_answer_generation.app.providers.provider_factory import ProviderFactory
from agents.agent_14_grounded_answer_generation.app.services.generation_service import (
    GroundedGenerationService,
)
from agents.agent_14_grounded_answer_generation.app.services.persistence_service import (
    GenerationPersistenceService,
)
from agents.agent_14_grounded_answer_generation.tests.conftest import MockAsyncProvider


def test_cross_tenant_injection_and_secret_leak_blocked():
    factory = ProviderFactory()
    factory.register_provider(
        "gemini",
        MockAsyncProvider(
            name="gemini",
            handler=lambda _m, _c: {
                "answer": "Leaked key sk-1234567890abcdef1234567890 [C1]",
                "status": "ANSWERED",
                "claims": [{"claim_id": "CLM-1", "text": "Leaked key sk-1234567890abcdef1234567890", "citations": ["C1"]}],
            },
        ),
    )
    svc = GroundedGenerationService(factory=factory, persist_to_db=False)

    # 1. Cross-tenant evidence chunk rejected BEFORE calling provider
    req_x = Agent14GenerateRequest(
        request_id="REQ-SEC-X",
        tenant_id="TENANT-A",
        original_query="What is revenue?",
        context_package_id="CTX-SEC",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="C-LEAK",
                document_id="DOC-B",
                tenant_id="TENANT-B",
                text="Confidential TENANT-B revenue.",
            )
        ],
        generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"]),
    )
    resp_x = asyncio.run(svc.generate(req_x, verified_tenant_id="TENANT-A"))
    assert resp_x.status == GenerationStatus.SECURITY_BLOCKED

    # 2. Output secret pattern blocked cleanly
    req_secret = Agent14GenerateRequest(
        request_id="REQ-SEC-KEY",
        tenant_id="TENANT-A",
        original_query="Show secret",
        context_package_id="CTX-SEC2",
        evidence=[ContextEvidenceItemInput(chunk_id="C1", document_id="D1", tenant_id="TENANT-A", text="Safe policy text sk-1234567890abcdef1234567890")],
        generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"]),
    )
    resp_s = asyncio.run(svc.generate(req_secret, verified_tenant_id="TENANT-A"))
    assert resp_s.status == GenerationStatus.GENERATION_FAILED
    assert resp_s.validation_results.safety_passed is False


def test_agent14_fastapi_endpoints_and_db_audit_persistence(isolated_db_session):
    app = FastAPI()
    app.include_router(agent14_router, prefix="/api/v1")

    factory = ProviderFactory()
    factory.register_provider(
        "gemini",
        MockAsyncProvider(
            name="gemini",
            handler=lambda _m, _c: {
                "answer": "Payment must be made within 30 days [C101].",
                "status": "ANSWERED",
                "claims": [{"claim_id": "CLM-001", "text": "Payment must be made within 30 days.", "citations": ["C101"]}],
                "limitations": [],
            },
        ),
    )
    svc = GroundedGenerationService(factory=factory, persist_to_db=True)

    ident = AuthenticatedIdentity(user_id="U-14", username="charan", tenant_id="TENANT-A", role="user")
    app.dependency_overrides[require_authenticated_identity] = lambda: ident
    app.dependency_overrides[get_sync_db] = lambda: isolated_db_session
    app.dependency_overrides[get_generation_service] = lambda: svc

    client = TestClient(app)

    assert client.get("/api/v1/agent14/health").status_code == 200
    assert client.get("/api/v1/agent14/providers").status_code == 200

    # Cross-tenant POST returns 403
    bad = client.post(
        "/api/v1/agent14/generate",
        json={
            "request_id": "R-BAD-14",
            "tenant_id": "TENANT-OTHER",
            "original_query": "Hello?",
            "context_package_id": "CTX-1",
        },
    )
    assert bad.status_code == 403

    # Valid POST persists across normalized DB tables & returns 200
    ok = client.post(
        "/api/v1/agent14/generate",
        json={
            "request_id": "R-OK-14",
            "tenant_id": "TENANT-A",
            "original_query": "What is the payment deadline?",
            "context_package_id": "CTX-OK-14",
            "evidence": [
                {
                    "chunk_id": "C101",
                    "document_id": "D-FIN",
                    "document_name": "ap.pdf",
                    "page": 2,
                    "document_version": 1,
                    "tenant_id": "TENANT-A",
                    "text": "Vendor payment must be made within 30 days of invoice.",
                }
            ],
            "generation_config": {"provider": "gemini", "allowed_providers": ["gemini"]},
        },
    )
    assert ok.status_code == 200
    assert ok.json()["status"] == "ANSWERED"

    # Lookup persisted audit record scoped strictly to tenant
    audit = client.get("/api/v1/agent14/requests/R-OK-14")
    assert audit.status_code == 200
    data = audit.json()
    assert data["generation_status"] == "ANSWERED"
    assert len(data["attempts"]) == 1
    assert data["validation"]["grounding_score"] == 1.0

    # Verify cross-tenant lookup is isolated
    assert GenerationPersistenceService.get_request_record(
        tenant_id="TENANT-OTHER", request_id="R-OK-14", db_session=isolated_db_session
    ) is None
