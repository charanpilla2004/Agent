"""Tests for business-tenant isolation across auth, documents, Agent 05 validation, and query-relevant retrieval."""
from datetime import datetime, timezone
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.main import app as gateway_app
from database.models import (
    Base,
    BusinessTenantModel,
    ConversationModel,
    DocumentModel,
    ElementModel,
    UserModel,
    UserSessionModel,
)
from agents.agent_05_query_intake_validation.app.middleware.authentication import get_sync_db


def test_business_tenant_signup_isolation_and_relevant_document_retrieval(tmp_path, monkeypatch):
    db_file = tmp_path / "tenant_e2e.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    # Patch SyncSessionLocal used by ChatOrchestrator & auth_routes
    import multi_agent_rag.services.agent_01_document_ingestion.app.core.chat_orchestrator as chat_orch_mod
    import backend.api.auth_routes as auth_routes_mod
    import database.connection as db_conn_mod

    monkeypatch.setattr(chat_orch_mod, "SyncSessionLocal", SessionLocal)
    monkeypatch.setattr(db_conn_mod, "SyncSessionLocal", SessionLocal)

    def override_agent5_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    async def override_auth_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    from multi_agent_rag.services.agent_01_document_ingestion.app.dependencies import get_db

    gateway_app.dependency_overrides[get_sync_db] = override_agent5_db
    gateway_app.dependency_overrides[get_db] = override_auth_db

    try:
        with SessionLocal() as sess:
            now = datetime.now(timezone.utc)
            sess.add_all([
                BusinessTenantModel(
                    tenant_id="finance_dept",
                    company_name="Finance Corp",
                    invite_code="FIN-SECRET-99",
                    is_active=True,
                ),
                BusinessTenantModel(
                    tenant_id="legal_ops",
                    company_name="Legal Ops LLP",
                    invite_code="LEG-SECRET-99",
                    is_active=True,
                ),
                DocumentModel(
                    id="DOC-FIN-1",
                    tenant_id="finance_dept",
                    version=1,
                    file_name="finance_leave_policy.pdf",
                    file_hash="h1",
                    mime_type="application/pdf",
                    file_size_bytes=500,
                    status="completed",
                    raw_storage_path="raw/fin1.pdf",
                    created_at=now,
                    updated_at=now,
                ),
                DocumentModel(
                    id="DOC-FIN-2",
                    tenant_id="finance_dept",
                    version=1,
                    file_name="finance_quarterly_tax.pdf",
                    file_hash="h2",
                    mime_type="application/pdf",
                    file_size_bytes=500,
                    status="completed",
                    raw_storage_path="raw/fin2.pdf",
                    created_at=now,
                    updated_at=now,
                ),
                DocumentModel(
                    id="DOC-LEG-1",
                    tenant_id="legal_ops",
                    version=1,
                    file_name="legal_nda_template.pdf",
                    file_hash="h3",
                    mime_type="application/pdf",
                    file_size_bytes=500,
                    status="completed",
                    raw_storage_path="raw/leg1.pdf",
                    created_at=now,
                    updated_at=now,
                ),
                ElementModel(
                    document_id="DOC-FIN-1",
                    page_number=1,
                    element_id="e1",
                    element_type="paragraph",
                    reading_order_index=0,
                    text="Employees receive 20 days of annual paid leave per year.",
                ),
                ElementModel(
                    document_id="DOC-FIN-2",
                    page_number=1,
                    element_id="e2",
                    element_type="table",
                    reading_order_index=0,
                    text="Q3 Corporate Tax Liability: 420000 USD due December 15.",
                ),
                ElementModel(
                    document_id="DOC-LEG-1",
                    page_number=1,
                    element_id="e3",
                    element_type="paragraph",
                    reading_order_index=0,
                    text="Confidential NDA governing vendor obligations and annual leave restrictions.",
                ),
            ])
            sess.commit()

        with TestClient(gateway_app) as client:
            # 0. Unauthenticated chat blocked (401)
            assert client.post("/api/v1/chat", json={"message": "What is annual leave?"}).status_code == 401

            # 1. Stranger cannot sign up into existing 'finance_dept' without valid invite code
            bad_signup = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "intruder",
                    "email": "intruder@outside.com",
                    "password": "password123",
                    "company_name": "Finance Dept",
                    "tenant_id": "finance_dept",
                },
            )
            assert bad_signup.status_code == 403

            # 2. Valid user with company invite code joins 'finance_dept'
            fin_signup = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "fin_alice",
                    "email": "alice@financecorp.com",
                    "password": "password123",
                    "company_name": "Finance Corp",
                    "tenant_id": "finance_dept",
                    "invite_code": "FIN-SECRET-99",
                },
            )
            assert fin_signup.status_code == 201
            fin_token = fin_signup.json()["access_token"]
            assert fin_signup.json()["user"]["tenant_id"] == "finance_dept"

            # 3. Clear cookies so TestClient doesn't auto-send fin_alice's cookie, verify unauthenticated still 401
            client.cookies.clear()
            assert client.post("/api/v1/chat", json={"message": "What is annual leave?"}).status_code == 401

            # 4. Spoofing X-Tenant-ID to 'legal_ops' on /api/v1/documents is blocked (403)
            spoof_docs = client.get(
                "/api/v1/documents",
                headers={"Authorization": f"Bearer {fin_token}", "X-Tenant-ID": "legal_ops"},
            )
            assert spoof_docs.status_code == 403

            # 5. Spoofing X-Tenant-ID to 'legal_ops' on /api/v1/chat still isolates to finance_dept ONLY
            #    and returns ONLY the query-relevant document (DOC-FIN-1 leave policy, NOT DOC-FIN-2 tax or DOC-LEG-1 NDA)
            chat_leave = client.post(
                "/api/v1/chat",
                headers={"Authorization": f"Bearer {fin_token}", "X-Tenant-ID": "legal_ops"},
                json={"message": "How many annual paid leave days do employees receive?"},
            )
            assert chat_leave.status_code == 200
            body_leave = chat_leave.json()
            cited_files = {s["file_name"] for s in body_leave["sources"]}
            assert "finance_leave_policy.pdf" in cited_files
            assert "legal_nda_template.pdf" not in cited_files
            assert "finance_quarterly_tax.pdf" not in cited_files

            # 6. Query with no matching content in company documents returns ZERO irrelevant documents
            chat_unrelated = client.post(
                "/api/v1/chat",
                headers={"Authorization": f"Bearer {fin_token}"},
                json={"message": "What is our Kubernetes deployment ingress YAML configuration?"},
            )
            assert chat_unrelated.status_code == 200
            assert chat_unrelated.json()["sources"] == []

            # 7. Create Agent 05 conversation/session, then logout revokes session
            conv_resp = client.post(
                "/api/v1/chat/conversations",
                headers={"Authorization": f"Bearer {fin_token}"},
                json={"title": "Finance Policy Chat"},
            )
            assert conv_resp.status_code == 201
            cid = conv_resp.json()["conversation_id"]
            sid = conv_resp.json()["session_id"]

            logout_resp = client.post(
                "/api/v1/auth/logout",
                headers={"Authorization": f"Bearer {fin_token}"},
            )
            assert logout_resp.status_code == 200

            revoked_msg = client.post(
                "/api/v1/chat/messages",
                headers={"Authorization": f"Bearer {fin_token}"},
                json={"conversation_id": cid, "session_id": sid, "message": "What is leave policy?"},
            )
            assert revoked_msg.status_code == 403
            assert revoked_msg.json()["error"]["code"] == "SESSION_REVOKED"
    finally:
        gateway_app.dependency_overrides.clear()
        engine.dispose()
