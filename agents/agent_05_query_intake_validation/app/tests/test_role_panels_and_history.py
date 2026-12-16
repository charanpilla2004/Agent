"""End-to-end tests for 3-tier role panels (User, Company Admin, Super Admin),
removal of static demo users/tenants, invite-code onboarding, and conversation history persistence.
"""
from datetime import datetime, timezone
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.main import app as gateway_app
from database.models import (
    Base,
    DocumentModel,
    ElementModel,
)
from agents.agent_05_query_intake_validation.app.middleware.authentication import get_sync_db
from multi_agent_rag.services.agent_01_document_ingestion.app.dependencies import get_db


def test_role_panels_no_static_users_and_conversation_history(tmp_path, monkeypatch):
    db_file = tmp_path / "role_panels_e2e.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    import multi_agent_rag.services.agent_01_document_ingestion.app.core.chat_orchestrator as chat_orch_mod
    import database.connection as db_conn_mod

    monkeypatch.setattr(chat_orch_mod, "SyncSessionLocal", SessionLocal)
    monkeypatch.setattr(db_conn_mod, "SyncSessionLocal", SessionLocal)

    def override_sync_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    async def override_async_db():
        db = SessionLocal()
        try:
            yield db_conn_mod.AsyncSessionAdapter(db)
        finally:
            db.close()

    gateway_app.dependency_overrides[get_sync_db] = override_sync_db
    gateway_app.dependency_overrides[get_db] = override_async_db

    try:
        with TestClient(gateway_app) as client:
            # 1. Verify no static demo accounts or pre-seeded super admins exist
            demo_resp = client.get("/api/v1/auth/demo-accounts")
            assert demo_resp.status_code == 200
            assert demo_resp.json() == []

            setup_resp = client.get("/api/v1/auth/setup-status")
            assert setup_resp.status_code == 200
            assert setup_resp.json()["has_super_admin"] is False
            assert setup_resp.json()["total_tenants"] == 0
            assert setup_resp.json()["total_users"] == 0

            # 2. Bootstrap the very first Platform Super Admin (succeeds without key when 0 super_admins exist)
            sa_resp = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "platform_root",
                    "email": "root@platform.io",
                    "password": "RootPassword123",
                    "full_name": "Platform Root",
                    "account_type": "super_admin",
                },
            )
            assert sa_resp.status_code == 201
            sa_token = sa_resp.json()["access_token"]
            assert sa_resp.json()["user"]["role"] == "super_admin"
            assert sa_resp.json()["user"]["tenant_id"] == "platform_admin"
            client.cookies.clear()

            # Second super_admin signup without valid setup key must be rejected
            monkeypatch.setenv("SUPER_ADMIN_SETUP_KEY", "MASTER-KEY-999")
            bad_sa = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "rogue_sa",
                    "email": "rogue@platform.io",
                    "password": "Password123",
                    "account_type": "super_admin",
                    "super_admin_key": "WRONG-KEY",
                },
            )
            assert bad_sa.status_code == 403

            # 3. Provision Company A ("Acme Corp" -> tenant_id "acme_corp") via Company Admin signup
            acme_admin_resp = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "acme_admin",
                    "email": "admin@acme.com",
                    "password": "AdminPassword123",
                    "full_name": "Acme Admin",
                    "account_type": "company_admin",
                    "company_name": "Acme Corp",
                    "tenant_id": "acme_corp",
                },
            )
            assert acme_admin_resp.status_code == 201
            acme_admin_token = acme_admin_resp.json()["access_token"]
            assert acme_admin_resp.json()["user"]["role"] == "admin"
            assert acme_admin_resp.json()["user"]["tenant_id"] == "acme_corp"
            client.cookies.clear()

            # Fetch Company A workspace & invite code
            ws_resp = client.get(
                "/api/v1/admin/workspace",
                headers={"Authorization": f"Bearer {acme_admin_token}"},
            )
            assert ws_resp.status_code == 200
            ws_data = ws_resp.json()
            assert ws_data["tenant_id"] == "acme_corp"
            assert ws_data["company_name"] == "Acme Corp"
            invite_code = ws_data["invite_code"]
            assert invite_code and len(invite_code) >= 6

            # Company Admin cannot access Super Admin overview
            assert (
                client.get(
                    "/api/v1/superadmin/overview",
                    headers={"Authorization": f"Bearer {acme_admin_token}"},
                ).status_code
                == 403
            )

            # Company Admin can provision a connected user directly inside acme_corp
            provision_resp = client.post(
                "/api/v1/admin/users",
                headers={"Authorization": f"Bearer {acme_admin_token}"},
                json={
                    "username": "acme_bob",
                    "email": "bob@acme.com",
                    "password": "BobPassword123",
                    "full_name": "Bob Employee",
                },
            )
            assert provision_resp.status_code == 201
            assert provision_resp.json()["role"] == "user"
            assert provision_resp.json()["tenant_id"] == "acme_corp"

            # 4. Employee joins Acme Corp via self-service Invite Code ("tenant_user")
            acme_user_resp = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "acme_alice",
                    "email": "alice@acme.com",
                    "password": "AlicePassword123",
                    "full_name": "Alice Employee",
                    "account_type": "tenant_user",
                    "tenant_id": "acme_corp",
                    "invite_code": invite_code,
                },
            )
            assert acme_user_resp.status_code == 201
            alice_token = acme_user_resp.json()["access_token"]
            assert acme_user_resp.json()["user"]["role"] == "user"
            assert acme_user_resp.json()["user"]["tenant_id"] == "acme_corp"
            client.cookies.clear()

            # User Panel Restrictions: Alice cannot access admin endpoints, superadmin, upload, or reprocess
            assert (
                client.get(
                    "/api/v1/admin/workspace",
                    headers={"Authorization": f"Bearer {alice_token}"},
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/admin/users",
                    headers={"Authorization": f"Bearer {alice_token}"},
                    json={"username": "valid_user", "email": "x@example.com", "password": "password123"},
                ).status_code
                == 403
            )
            assert (
                client.get(
                    "/api/v1/superadmin/overview",
                    headers={"Authorization": f"Bearer {alice_token}"},
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/upload",
                    headers={"Authorization": f"Bearer {alice_token}"},
                    files={"file": ("test.txt", b"hello", "text/plain")},
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/processing/reprocess/DOC-MISSING",
                    headers={"Authorization": f"Bearer {alice_token}"},
                ).status_code
                == 403
            )
            # Company Admin passes upload/reprocess RBAC (gets 404 for nonexistent doc instead of 403)
            assert (
                client.post(
                    "/api/v1/processing/reprocess/DOC-MISSING",
                    headers={"Authorization": f"Bearer {acme_admin_token}"},
                ).status_code
                == 404
            )

            # 5. Provision Company B ("Beta Health" -> "beta_health") & seed tenant-isolated documents
            beta_admin_resp = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "beta_admin",
                    "email": "admin@betahealth.com",
                    "password": "BetaPassword123",
                    "account_type": "company_admin",
                    "company_name": "Beta Health",
                    "tenant_id": "beta_health",
                },
            )
            assert beta_admin_resp.status_code == 201
            beta_admin_token = beta_admin_resp.json()["access_token"]
            client.cookies.clear()

            acme_pdf = tmp_path / "acme_travel_policy.pdf"
            acme_pdf.write_bytes(b"%PDF-1.4\n% Acme Travel Policy\n")

            with SessionLocal() as sess:
                now = datetime.now(timezone.utc)
                sess.add_all([
                    DocumentModel(
                        id="DOC-ACME-POLICY",
                        tenant_id="acme_corp",
                        version=1,
                        file_name="acme_travel_policy.pdf",
                        file_hash="ha1",
                        mime_type="application/pdf",
                        file_size_bytes=acme_pdf.stat().st_size,
                        status="completed",
                        raw_storage_path=str(acme_pdf),
                        created_at=now,
                        updated_at=now,
                    ),
                    DocumentModel(
                        id="DOC-BETA-SECRET",
                        tenant_id="beta_health",
                        version=1,
                        file_name="beta_patient_protocol.pdf",
                        file_hash="hb1",
                        mime_type="application/pdf",
                        file_size_bytes=256,
                        status="completed",
                        raw_storage_path="raw/beta_proto.pdf",
                        created_at=now,
                        updated_at=now,
                    ),
                    ElementModel(
                        document_id="DOC-ACME-POLICY",
                        page_number=1,
                        element_id="ea1",
                        element_type="paragraph",
                        reading_order_index=0,
                        text="Acme Corp reimburses business travel flights up to 1500 USD per trip.",
                    ),
                    ElementModel(
                        document_id="DOC-BETA-SECRET",
                        page_number=1,
                        element_id="eb1",
                        element_type="paragraph",
                        reading_order_index=0,
                        text="Beta Health travel flights are strictly restricted to medical airlift.",
                    ),
                ])
                sess.commit()

            # Cross-tenant workspace inspection blocked for Beta Admin
            assert (
                client.get(
                    "/api/v1/admin/workspace?tenant_id=acme_corp",
                    headers={"Authorization": f"Bearer {beta_admin_token}"},
                ).status_code
                == 403
            )

            # Company Admin can open & view their company's uploaded document file; other tenants cannot
            open_doc_resp = client.get(
                "/api/v1/documents/DOC-ACME-POLICY/file",
                headers={"Authorization": f"Bearer {acme_admin_token}"},
            )
            assert open_doc_resp.status_code == 200
            assert b"%PDF-1.4" in open_doc_resp.content
            assert "inline" in open_doc_resp.headers.get("content-disposition", "")

            cross_doc_resp = client.get(
                "/api/v1/documents/DOC-ACME-POLICY/file",
                headers={"Authorization": f"Bearer {beta_admin_token}"},
            )
            assert cross_doc_resp.status_code == 404

            # 6. User creates a conversation, validates via Agent 05, asks a question via /chat, and reloads history
            conv_resp = client.post(
                "/api/v1/chat/conversations",
                headers={"Authorization": f"Bearer {alice_token}"},
                json={"title": "Travel Policy Question"},
            )
            assert conv_resp.status_code == 201
            conv_id = conv_resp.json()["conversation_id"]
            sess_id = conv_resp.json()["session_id"]

            intake_resp = client.post(
                "/api/v1/chat/messages",
                headers={"Authorization": f"Bearer {alice_token}"},
                json={
                    "conversation_id": conv_id,
                    "session_id": sess_id,
                    "message": "What is our business travel flight reimbursement?",
                },
            )
            assert intake_resp.status_code == 200
            assert intake_resp.json()["tenant_id"] == "acme_corp"

            chat_resp = client.post(
                "/api/v1/chat",
                headers={"Authorization": f"Bearer {alice_token}"},
                json={
                    "conversation_id": conv_id,
                    "session_id": sess_id,
                    "message": "What is our business travel flight reimbursement?",
                },
            )
            assert chat_resp.status_code == 200
            chat_data = chat_resp.json()
            assert "response" in chat_data
            assert "1500 USD" in chat_data["response"] or any("1500 USD" in s.get("snippet", "") for s in chat_data.get("sources", []))
            assert "Beta Health" not in chat_data["response"]
            assert all(s["file_name"] == "acme_travel_policy.pdf" for s in chat_data.get("sources", []))

            # Verify query executed through Agent 05 for Alice's connected tenant ('acme_corp')
            trace0 = chat_data["orchestration_trace"][0]
            assert trace0["agent_id"] == "agent_05_query_intake_validation"
            assert trace0["details"]["tenant_id"] == "acme_corp"
            assert trace0["details"]["dispatch_status"] == "DISPATCHED_INTERNAL"

            from database.models import ChatRequestModel
            with SessionLocal() as sess:
                req_row = sess.query(ChatRequestModel).filter(ChatRequestModel.request_id == trace0["details"]["request_id"]).first()
                assert req_row is not None
                assert req_row.tenant_id == "acme_corp"
                assert req_row.status == "VALIDATED"

            # Cross-tenant user attempting to run /chat using Alice's conversation_id is blocked by Agent 05
            cross_chat = client.post(
                "/api/v1/chat",
                headers={"Authorization": f"Bearer {beta_admin_token}"},
                json={"conversation_id": conv_id, "session_id": sess_id, "message": "What is our policy?"},
            )
            assert cross_chat.status_code in (403, 404)
            assert cross_chat.json()["status"] == "REJECTED"

            # Conversation History persistence check
            hist_resp = client.get(
                f"/api/v1/chat/conversations/{conv_id}/messages",
                headers={"Authorization": f"Bearer {alice_token}"},
            )
            assert hist_resp.status_code == 200
            msgs = hist_resp.json()["messages"]
            assert len(msgs) == 2
            assert msgs[0]["role"] == "user"
            assert "business travel" in msgs[0]["content"]
            assert msgs[1]["role"] == "assistant"
            assert msgs[1]["content"] == chat_data["response"]

            # Another tenant's admin cannot read Alice's conversation history
            assert (
                client.get(
                    f"/api/v1/chat/conversations/{conv_id}/messages",
                    headers={"Authorization": f"Bearer {beta_admin_token}"},
                ).status_code
                == 403
            )

            # 7. Super Admin sees all tenants & users and can inspect any tenant
            overview_resp = client.get(
                "/api/v1/superadmin/overview",
                headers={"Authorization": f"Bearer {sa_token}"},
            )
            assert overview_resp.status_code == 200
            overview = overview_resp.json()
            tenant_ids = {t["tenant_id"] for t in overview["tenants"]}
            assert {"acme_corp", "beta_health"}.issubset(tenant_ids)
            assert overview["platform_stats"]["total_tenants"] >= 2
            assert overview["platform_stats"]["total_users"] >= 5

            # Super Admin can inspect Acme Corp workspace
            sa_ws = client.get(
                "/api/v1/admin/workspace?tenant_id=acme_corp",
                headers={"Authorization": f"Bearer {sa_token}"},
            )
            assert sa_ws.status_code == 200
            assert sa_ws.json()["tenant_id"] == "acme_corp"

            # Super Admin can inspect Acme Corp documents via X-Tenant-ID
            sa_docs = client.get(
                "/api/v1/documents",
                headers={"Authorization": f"Bearer {sa_token}", "X-Tenant-ID": "acme_corp"},
            )
            assert sa_docs.status_code == 200
            assert any(d["document_id"] == "DOC-ACME-POLICY" for d in sa_docs.json())

            # 8. Conversation deletion & tenant/owner isolation
            # Cross-tenant user and another user in the same tenant cannot delete Alice's conversation
            assert (
                client.delete(
                    f"/api/v1/chat/conversations/{conv_id}",
                    headers={"Authorization": f"Bearer {beta_admin_token}"},
                ).status_code
                == 403
            )
            assert (
                client.delete(
                    f"/api/v1/chat/conversations/{conv_id}",
                    headers={"Authorization": f"Bearer {acme_admin_token}"},
                ).status_code
                == 403
            )

            # Owner Alice can delete her own conversation cleanly
            del_conv_resp = client.delete(
                f"/api/v1/chat/conversations/{conv_id}",
                headers={"Authorization": f"Bearer {alice_token}"},
            )
            assert del_conv_resp.status_code == 200
            assert del_conv_resp.json()["status"] == "deleted"
            assert del_conv_resp.json()["conversation_id"] == conv_id

            # Deleted conversation no longer appears in Alice's history or message retrieval
            after_list = client.get(
                "/api/v1/chat/conversations",
                headers={"Authorization": f"Bearer {alice_token}"},
            )
            assert after_list.status_code == 200
            assert all(c["conversation_id"] != conv_id for c in after_list.json()["conversations"])
            assert (
                client.get(
                    f"/api/v1/chat/conversations/{conv_id}/messages",
                    headers={"Authorization": f"Bearer {alice_token}"},
                ).status_code
                == 403
            )
    finally:
        gateway_app.dependency_overrides.clear()


def test_document_upload_logs_all_document_pipeline_agents(tmp_path):
    """Verify ProcessingOrchestrator logs all 4 Document Pipeline agents (A1-A4) cleanly in job.execution_logs."""
    from multi_agent_rag.services.agent_01_document_ingestion.app.core.processing_orchestrator import (
        ProcessingOrchestrator,
    )
    from multi_agent_rag.services.agent_01_document_ingestion.app.storage.artifact_repository import (
        ArtifactRepository,
    )
    from multi_agent_rag.services.agent_01_document_ingestion.app.storage.object_storage import (
        LocalDiskStorage,
    )
    from database.models import JobModel

    db_file = tmp_path / "pipeline_logs.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    sample_file = tmp_path / "company_leave_policy.txt"
    sample_file.write_text(
        "Annual Leave Policy 2026\nEmployees receive 20 paid leave days per year plus 10 public holidays.\n",
        encoding="utf-8",
    )

    doc_id = "DOC-LOGS-1"
    job_id = "JOB-LOGS-1"
    tenant_id = "acme_logs_test"
    now = datetime.now(timezone.utc)

    import shutil
    try:
        with SessionLocal() as sess:
            sess.add(
                DocumentModel(
                    id=doc_id,
                    tenant_id=tenant_id,
                    version=1,
                    file_name="company_leave_policy.txt",
                    file_hash="hash_logs_1",
                    mime_type="text/plain",
                    file_size_bytes=sample_file.stat().st_size,
                    status="received",
                    raw_storage_path=str(sample_file),
                    created_at=now,
                    updated_at=now,
                )
            )
            sess.add(
                JobModel(
                    id=job_id,
                    document_id=doc_id,
                    tenant_id=tenant_id,
                    status="received",
                    stage="ingestion",
                    progress_percentage=0.0,
                    execution_logs=[],
                    step_telemetry={},
                    created_at=now,
                    updated_at=now,
                )
            )
            sess.commit()

            orch = ProcessingOrchestrator(
                artifact_repo=ArtifactRepository(storage=LocalDiskStorage(base_dir=tmp_path / "artifacts"))
            )
            orch.process_document(
                db_session=sess,
                job_id=job_id,
                document_id=doc_id,
                tenant_id=tenant_id,
                file_path=sample_file,
                mime_type="text/plain",
            )

            job = sess.query(JobModel).filter(JobModel.id == job_id).first()
            assert job is not None
            assert job.status == "completed"
            assert job.progress_percentage == 100.0
            agent_ids = [entry.get("agent_id") for entry in (job.execution_logs or [])]
            assert agent_ids.count("agent_01_document_ingestion") >= 7
            assert agent_ids.count("agent_02_document_cleaning_enrichment") >= 10
            assert agent_ids.count("agent_03_intelligent_chunking") >= 9
            assert agent_ids.count("agent_04_indexing_embedding") >= 12
            passed_steps = [e.get("step_name", "") for e in (job.execution_logs or []) if e.get("status") == "PASSED"]
            assert any("Step 10:" in s for s in passed_steps)
            assert any("Step 12:" in s for s in passed_steps)
    finally:
        for folder in ("enriched", "chunks", "indexes"):
            shutil.rmtree(f"storage_data/{folder}/{tenant_id}", ignore_errors=True)


def test_upload_rules_and_duplicate_content_different_filenames(tmp_path, monkeypatch):
    """Verify upload rules block unsupported/spoofed files AND block duplicate binary or text content even under different filenames."""
    db_file = tmp_path / "upload_rules.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    import database.connection as db_conn_mod
    import backend.api.upload_routes as upload_routes_mod

    monkeypatch.setattr(db_conn_mod, "SyncSessionLocal", SessionLocal)
    monkeypatch.setattr(upload_routes_mod.settings, "STORAGE_BASE_DIR", str(tmp_path / "storage"))
    monkeypatch.setattr(upload_routes_mod, "run_in_process_task", lambda *a, **kw: None)

    def override_sync_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    async def override_async_db():
        db = SessionLocal()
        try:
            yield db_conn_mod.AsyncSessionAdapter(db)
        finally:
            db.close()

    gateway_app.dependency_overrides[get_sync_db] = override_sync_db
    gateway_app.dependency_overrides[get_db] = override_async_db

    try:
        with TestClient(gateway_app) as client:
            # Create Company A and Company B Admins
            a_resp = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "rules_admin_a",
                    "email": "admin_a@rules.com",
                    "password": "Password123",
                    "account_type": "company_admin",
                    "company_name": "Rules Alpha",
                    "tenant_id": "rules_alpha",
                },
            )
            assert a_resp.status_code == 201
            token_a = a_resp.json()["access_token"]
            client.cookies.clear()

            b_resp = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "rules_admin_b",
                    "email": "admin_b@rules.com",
                    "password": "Password123",
                    "account_type": "company_admin",
                    "company_name": "Rules Beta",
                    "tenant_id": "rules_beta",
                },
            )
            assert b_resp.status_code == 201
            token_b = b_resp.json()["access_token"]
            client.cookies.clear()

            # 1. Validation Rule: Executable extension (.exe) blocked (400)
            bad_ext = client.post(
                "/api/v1/upload",
                headers={"Authorization": f"Bearer {token_a}"},
                files={"file": ("malware.exe", b"MZ\x90\x00binary", "application/octet-stream")},
            )
            assert bad_ext.status_code == 400

            # 2. Validation Rule: Spoofed .pdf header (not starting with %PDF-) blocked (400)
            spoof_pdf = client.post(
                "/api/v1/upload",
                headers={"Authorization": f"Bearer {token_a}"},
                files={"file": ("fake.pdf", b"This is plain text pretending to be a PDF", "application/pdf")},
            )
            assert spoof_pdf.status_code == 400
            assert "PDF" in spoof_pdf.json()["detail"]["error_message"]

            # 3. Valid initial document upload succeeds (202)
            doc_bytes = b"Company Travel & Leave Policy 2026: All full-time employees receive 22 days paid leave and 1200 USD annual travel allowance."
            first = client.post(
                "/api/v1/upload",
                headers={"Authorization": f"Bearer {token_a}"},
                files={"file": ("leave_policy_v1.txt", doc_bytes, "text/plain")},
            )
            assert first.status_code == 202

            # 4. Duplicate Rule (exact binary match with DIFFERENT filename) blocked (409)
            dup_binary = client.post(
                "/api/v1/upload",
                headers={"Authorization": f"Bearer {token_a}"},
                files={"file": ("completely_different_name.txt", doc_bytes, "text/plain")},
            )
            assert dup_binary.status_code == 409
            assert dup_binary.json()["detail"]["error_type"] == "DuplicateDocumentError"
            assert dup_binary.json()["detail"]["match_type"] == "binary_hash"
            assert "leave_policy_v1.txt" in dup_binary.json()["detail"]["error_message"]

            # 5. Duplicate Rule (different filename AND different whitespace/bytes, same content) blocked (409)
            reformatted_bytes = b"  Company Travel & Leave Policy 2026:\r\nAll full-time employees receive 22 days paid leave   and 1200 USD annual travel allowance.\r\n"
            dup_content = client.post(
                "/api/v1/upload",
                headers={"Authorization": f"Bearer {token_a}"},
                files={"file": ("renamed_resaved_copy.txt", reformatted_bytes, "text/plain")},
            )
            assert dup_content.status_code == 409
            assert dup_content.json()["detail"]["error_type"] == "DuplicateDocumentError"
            assert dup_content.json()["detail"]["match_type"] == "content_hash"
            assert "leave_policy_v1.txt" in dup_content.json()["detail"]["error_message"]

            # 6. Tenant isolation: Company B can still upload the exact same content into its own workspace (202)
            other_tenant = client.post(
                "/api/v1/upload",
                headers={"Authorization": f"Bearer {token_b}"},
                files={"file": ("beta_leave_policy.txt", doc_bytes, "text/plain")},
            )
            assert other_tenant.status_code == 202

            first_doc_id = first.json()["document_id"]

            # 7. Standard company user cannot delete documents (403)
            u_create = client.post(
                "/api/v1/admin/users",
                headers={"Authorization": f"Bearer {token_a}"},
                json={"username": "rules_user_a", "email": "user_a@rules.com", "password": "Password123"},
            )
            assert u_create.status_code == 201
            u_login = client.post(
                "/api/v1/auth/login",
                json={"username_or_email": "rules_user_a", "password": "Password123"},
            )
            assert u_login.status_code == 200
            user_a_token = u_login.json()["access_token"]
            client.cookies.clear()

            assert (
                client.delete(
                    f"/api/v1/documents/{first_doc_id}",
                    headers={"Authorization": f"Bearer {user_a_token}"},
                ).status_code
                == 403
            )

            # 8. Cross-tenant Admin B cannot delete Company A's document (404)
            assert (
                client.delete(
                    f"/api/v1/documents/{first_doc_id}",
                    headers={"Authorization": f"Bearer {token_b}"},
                ).status_code
                == 404
            )

            # 9. Company Admin A can delete their document and subsequently upload a fresh copy
            del_resp = client.delete(
                f"/api/v1/documents/{first_doc_id}",
                headers={"Authorization": f"Bearer {token_a}"},
            )
            assert del_resp.status_code == 200
            assert del_resp.json()["status"] == "deleted"

            reupload_after_del = client.post(
                "/api/v1/upload",
                headers={"Authorization": f"Bearer {token_a}"},
                files={"file": ("leave_policy_v2.txt", doc_bytes, "text/plain")},
            )
            assert reupload_after_del.status_code == 202
    finally:
        gateway_app.dependency_overrides.clear()

