"""Security & FastAPI API Tests for Agent 13: Cross-Tenant Isolation, KB ACL, Revocation & Endpoints."""
from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.testclient import TestClient

from database.models import DocumentMetadataRegistryModel, DocumentModel
from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_13_context_engineering_assembly.app.api.health import router as health_router
from agents.agent_13_context_engineering_assembly.app.api.routes import get_context_service, router as context_router
from agents.agent_13_context_engineering_assembly.app.schemas.input_schema import (
    Agent13AssembleRequest,
    ApprovedEvidenceInput,
)
from agents.agent_13_context_engineering_assembly.app.schemas.output_schema import ContextPackageStatus
from agents.agent_13_context_engineering_assembly.app.services.context_assembly_service import ContextAssemblyService


def test_cross_tenant_kb_revoked_and_version_mismatch_security_blocks(isolated_db_session):
    now = datetime.now(timezone.utc)
    isolated_db_session.add_all([
        DocumentModel(
            id="DOC-REVOKED",
            tenant_id="TENANT-A",
            version=1,
            file_name="revoked.pdf",
            file_hash="hr",
            mime_type="application/pdf",
            file_size_bytes=100,
            status="revoked",
            raw_storage_path="raw/rev.pdf",
            created_at=now,
            updated_at=now,
        ),
        DocumentMetadataRegistryModel(
            document_id="DOC-ADMIN-ONLY",
            tenant_id="TENANT-A",
            knowledge_base_id="KB-EXEC",
            domain="HR",
            document_type="POLICY",
            processing_status="completed",
            version=1,
            is_active=True,
            allowed_roles=["admin"],
            allowed_group_ids=[],
        ),
    ])
    isolated_db_session.commit()

    svc = ContextAssemblyService(persist_to_db=False)
    req = Agent13AssembleRequest(
        request_id="REQ-SEC-ALL-BAD",
        tenant_id="TENANT-A",
        knowledge_base_ids=["KB-GENERAL"],
        user_roles=["employee"],
        original_query="What are executive secrets?",
        approved_evidence=[
            ApprovedEvidenceInput(chunk_id="X1", document_id="DOC-B", tenant_id="TENANT-B", text="Secret B"),
            ApprovedEvidenceInput(chunk_id="X2", document_id="DOC-REVOKED", tenant_id="TENANT-A", text="Revoked"),
            ApprovedEvidenceInput(chunk_id="X3", document_id="DOC-ADMIN-ONLY", tenant_id="TENANT-A", knowledge_base_id="KB-EXEC", text="Admin only"),
            ApprovedEvidenceInput(chunk_id="X4", document_id="DOC-UNAPP", tenant_id="TENANT-A", approved=False, text="Unapproved"),
        ],
    )
    pkg = svc.assemble(req, verified_tenant_id="TENANT-A", db_session=isolated_db_session)
    assert pkg.status == ContextPackageStatus.SECURITY_REJECTED
    assert pkg.evidence == []
    assert pkg.validation.tenant_validated is False

    # Tenant ID spoofing mismatch must also reject
    pkg_spoof = svc.assemble(req, verified_tenant_id="TENANT-DIFFERENT", db_session=isolated_db_session)
    assert pkg_spoof.status == ContextPackageStatus.SECURITY_REJECTED


def test_agent13_fastapi_endpoints_auth_and_lookup(isolated_db_session):
    app = FastAPI()
    app.include_router(health_router, prefix="/api/v1")
    app.include_router(context_router, prefix="/api/v1")

    identity = AuthenticatedIdentity(
        user_id="USR-13",
        username="bob",
        tenant_id="TENANT-A",
        role="user",
    )
    app.dependency_overrides[require_authenticated_identity] = lambda: identity
    app.dependency_overrides[get_sync_db] = lambda: isolated_db_session
    app.dependency_overrides[get_context_service] = lambda: ContextAssemblyService(persist_to_db=True)

    client = TestClient(app)

    assert client.get("/api/v1/agent-13/health").status_code == 200
    assert client.get("/api/v1/agent-13/ready").status_code == 200

    # Cross-tenant POST must return 403
    bad = client.post(
        "/api/v1/agent-13/context/assemble",
        json={"request_id": "R-BAD", "tenant_id": "TENANT-OTHER", "original_query": "hi"},
    )
    assert bad.status_code == 403

    # Valid POST succeeds and is retrievable via GET /context/{context_id}
    ok = client.post(
        "/api/v1/agent-13/context/assemble",
        json={
            "request_id": "R-OK",
            "tenant_id": "TENANT-A",
            "original_query": "What is our payment deadline?",
            "approved_evidence": [
                {
                    "chunk_id": "C-OK-1",
                    "document_id": "D-FIN-1",
                    "tenant_id": "TENANT-A",
                    "source_filename": "ap_policy.pdf",
                    "page_start": 1,
                    "section_path": "AP",
                    "document_version": 1,
                    "text": "Vendor invoices are payable within 30 days net.",
                    "relevance_score": 0.91,
                }
            ],
        },
    )
    assert ok.status_code == 200
    pkg_json = ok.json()
    assert pkg_json["status"] == "READY_FOR_GENERATION"
    ctx_id = pkg_json["context_id"]

    fetched = client.get(f"/api/v1/agent-13/context/{ctx_id}")
    assert fetched.status_code == 200
    assert fetched.json()["request_id"] == "R-OK"

    val_resp = client.post("/api/v1/agent-13/context/validate", json=pkg_json)
    assert val_resp.status_code == 200
    assert val_resp.json()["ready_for_agent_14"] is True
