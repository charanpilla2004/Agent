"""Integration Tests: FastAPI Endpoints, Batched SQLite DB Persistence & Bounded Regeneration Loop."""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_14_grounded_answer_generation.app.models.citation_models import ValidatedCitation
from agents.agent_14_grounded_answer_generation.app.models.response_models import (
    Agent14GenerateResponse,
    GenerationStatus,
)
from agents.agent_15_claim_verification.app.api.schemas.request import (
    Agent15VerifyRequest,
    CitationRefInput,
    EvidenceChunkInput,
    VerificationConfigInput,
)
from agents.agent_15_claim_verification.app.graph.workflow import Agent15VerificationWorkflow
from agents.agent_15_claim_verification.app.main import create_app
from agents.agent_15_claim_verification.app.models.enums import (
    OverallVerificationStatus,
    VerificationNextAction,
)
from agents.agent_15_claim_verification.interface import Agent15Interface
from database.models import (
    Base,
    CitationValidationRecordModel,
    ClaimEvidenceMappingModel,
    VerificationAuditLogModel,
    VerificationClaimModel,
    VerificationReportModel,
    VerificationRequestModel,
)


def _setup_test_app(tenant_id: str = "TENANT-A"):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)

    app = create_app()

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def _override_auth():
        return AuthenticatedIdentity(
            user_id="USER-101",
            username="tester",
            tenant_id=tenant_id,
            role="user",
        )

    app.dependency_overrides[get_sync_db] = _override_db
    app.dependency_overrides[require_authenticated_identity] = _override_auth
    return app, SessionLocal


def test_fastapi_endpoints_and_db_persistence():
    app, SessionLocal = _setup_test_app("TENANT-A")
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200

    payload = {
        "request_id": "REQ-INT-1",
        "tenant_id": "TENANT-A",
        "knowledge_base_id": "KB-HR",
        "query": "What is the late payment penalty?",
        "generated_answer": "The late payment penalty is 2%. [CIT-1]",
        "citations": [{"citation_id": "CIT-1", "chunk_id": "CHK-1", "document_id": "DOC-1"}],
        "evidence": [
            {
                "chunk_id": "CHK-1",
                "document_id": "DOC-1",
                "text": "The late payment penalty is 2%.",
                "tenant_id": "TENANT-A",
                "knowledge_base_id": "KB-HR",
            }
        ],
    }

    resp = client.post("/api/v1/verification/verify", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["overall_status"] == "VERIFIED"

    claims_resp = client.post("/api/v1/verification/claims", json=payload)
    assert claims_resp.status_code == 200
    assert len(claims_resp.json()) == 1

    cits_resp = client.post("/api/v1/verification/citations", json=payload)
    assert cits_resp.status_code == 200
    assert cits_resp.json()[0]["is_valid"] is True

    fetch_resp = client.get("/api/v1/verification/REQ-INT-1")
    assert fetch_resp.status_code == 200
    assert fetch_resp.json()["request_id"] == "REQ-INT-1"

    # Verify DB rows committed across normalized tables
    db = SessionLocal()
    try:
        assert db.query(VerificationRequestModel).count() == 1
        assert db.query(VerificationClaimModel).count() >= 1
        assert db.query(ClaimEvidenceMappingModel).count() >= 1
        assert db.query(CitationValidationRecordModel).count() == 1
        assert db.query(VerificationReportModel).count() == 1
        assert db.query(VerificationAuditLogModel).count() == 1
    finally:
        db.close()


def test_bounded_regeneration_repairs_and_never_auto_approves_on_exhaustion():
    wf = Agent15VerificationWorkflow()
    req = Agent15VerifyRequest(
        request_id="REQ-INT-REGEN",
        tenant_id="TENANT-A",
        knowledge_base_id="KB-FIN",
        query="What is the late payment penalty?",
        generated_answer="The late payment penalty is 5%. [CIT-1]",
        citations=[CitationRefInput(citation_id="CIT-1", chunk_id="CHK-1", document_id="DOC-1")],
        evidence=[
            EvidenceChunkInput(
                chunk_id="CHK-1",
                document_id="DOC-1",
                text="The late payment penalty is 2%.",
                tenant_id="TENANT-A",
                knowledge_base_id="KB-FIN",
            )
        ],
        verification_config=VerificationConfigInput(max_regeneration_attempts=2),
    )

    # Case A: Regenerator repairs the wrong figure to 2% -> passes on attempt 1
    def _good_regen(cur_req, prev_report):
        assert prev_report.correction_instructions is not None
        assert prev_report.correction_instructions.target_agent == "AGENT_14"
        return "The late payment penalty is 2%. [CIT-1]"

    repaired = wf.run(request=req, verified_tenant_id="TENANT-A", regenerator=_good_regen)
    assert repaired.overall_status == OverallVerificationStatus.VERIFIED
    assert repaired.regeneration_count == 1
    assert repaired.next_action == VerificationNextAction.APPROVE_DELIVERY

    # Case B: Bad regenerator keeps repeating wrong numbers -> bounded at 2 & NEVER approved!
    def _bad_regen(cur_req, prev_report):
        return f"The late payment penalty is {7 + prev_report.regeneration_count}%. [CIT-1]"

    exhausted = wf.run(request=req, verified_tenant_id="TENANT-A", regenerator=_bad_regen)
    assert exhausted.regeneration_count == 2
    assert exhausted.overall_status == OverallVerificationStatus.NEEDS_CORRECTION
    assert exhausted.next_action == VerificationNextAction.ESCALATE_HUMAN_REVIEW


def test_agent15_interface_bridge_from_agent14_output():
    a14_resp = Agent14GenerateResponse(
        request_id="REQ-BRIDGE-1",
        tenant_id="TENANT-A",
        context_package_id="CTX-1",
        trace_id="TRACE-1",
        answer="Permanent employees receive 26 weeks of paid maternity leave. [CHK-1]",
        status=GenerationStatus.ANSWERED,
        citations=[
            ValidatedCitation(
                chunk_id="CHK-1",
                document_id="DOC-1",
                page=2,
            )
        ],
    )
    rep = Agent15Interface.verify_from_upstream(
        request_id="REQ-BRIDGE-1",
        tenant_id="TENANT-A",
        query="How much maternity leave do employees receive?",
        agent14_response=a14_resp,
        fallback_evidence_items=[
            {
                "chunk_id": "CHK-1",
                "document_id": "DOC-1",
                "tenant_id": "TENANT-A",
                "page_number": 2,
                "text": "Permanent employees receive 26 weeks of paid maternity leave.",
            }
        ],
    )
    assert rep.overall_status == OverallVerificationStatus.VERIFIED
