"""Pytest fixtures for Agent 06 unit, security, integration, and e2e tests."""
from datetime import datetime, timezone
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient
from database.models import Base, BusinessTenantModel, DocumentMetadataRegistryModel, DocumentModel, UserModel


@pytest.fixture()
def offline_llm():
    """Deterministic offline LLM client fixture (never makes external network calls)."""
    return StructuredLLMClient(enabled=False)


@pytest.fixture()
def isolated_db(tmp_path):
    """Isolated SQLite database seeded with multi-tenant KBs, ACLs, versions & roles."""
    db_path = tmp_path / "agent06_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    now = datetime.now(timezone.utc)
    with SessionLocal() as sess:
        sess.add_all([
            BusinessTenantModel(tenant_id="TENANT-A", company_name="Tenant A Corp", is_active=True),
            BusinessTenantModel(tenant_id="TENANT-B", company_name="Tenant B Corp", is_active=True),
            UserModel(
                id="USER-A",
                username="user_a",
                email="user_a@tenanta.com",
                hashed_password="x",
                tenant_id="TENANT-A",
                role="employee",
                is_active=True,
            ),
            UserModel(
                id="USER-C",
                username="user_c",
                email="user_c@tenanta.com",
                hashed_password="x",
                tenant_id="TENANT-A",
                role="manager",
                is_active=True,
            ),
            UserModel(
                id="USER-B",
                username="user_b",
                email="user_b@tenantb.com",
                hashed_password="x",
                tenant_id="TENANT-B",
                role="admin",
                is_active=True,
            ),
            # Public HR Leave & Remote Work policies in TENANT-A
            DocumentMetadataRegistryModel(
                document_id="DOC-A-HR-2024",
                tenant_id="TENANT-A",
                knowledge_base_id="KB-HR-001",
                domain="HR",
                subdomain="LEAVE_MANAGEMENT",
                document_type="POLICY",
                processing_status="INDEXED",
                vector_collection="tenant_a_documents",
                version=1,
                is_active=True,
                sensitivity_level="public",
                allowed_roles=[],
                title="2024 Leave Policy",
                file_name="leave_policy_2024.pdf",
                chunk_count=12,
                created_at=now,
                updated_at=now,
            ),
            DocumentMetadataRegistryModel(
                document_id="DOC-A-HR-2025",
                tenant_id="TENANT-A",
                knowledge_base_id="KB-HR-001",
                domain="HR",
                subdomain="LEAVE_MANAGEMENT",
                document_type="POLICY",
                processing_status="INDEXED",
                vector_collection="tenant_a_documents",
                version=2,
                is_active=True,
                sensitivity_level="public",
                allowed_roles=[],
                title="2025 Leave Policy",
                file_name="leave_policy_2025.pdf",
                chunk_count=14,
                created_at=now,
                updated_at=now,
            ),
            DocumentMetadataRegistryModel(
                document_id="DOC-A-SEC-01",
                tenant_id="TENANT-A",
                knowledge_base_id="KB-TECH-SEC-001",
                domain="TECHNOLOGY",
                subdomain="SECURITY",
                document_type="POLICY",
                processing_status="INDEXED",
                vector_collection="tenant_a_documents",
                version=1,
                is_active=True,
                sensitivity_level="public",
                allowed_roles=[],
                title="Remote Work & Cybersecurity Controls",
                file_name="remote_security_policy.pdf",
                chunk_count=10,
                created_at=now,
                updated_at=now,
            ),
            # Confidential executive compensation report accessible ONLY to USER-C / managers/admins
            DocumentMetadataRegistryModel(
                document_id="DOC-A-CONF-EXEC",
                tenant_id="TENANT-A",
                knowledge_base_id="KB-FIN-CONF-001",
                domain="FINANCE",
                subdomain="FINANCIAL_REPORTING",
                document_type="FINANCIAL_REPORT",
                processing_status="INDEXED",
                vector_collection="tenant_a_documents",
                version=1,
                is_active=True,
                sensitivity_level="confidential",
                allowed_roles=["manager", "admin", "executive"],
                title="Executive Board M&A Financials",
                file_name="conf_board_ma.pdf",
                chunk_count=8,
                created_at=now,
                updated_at=now,
            ),
            # Failed & Deleted & Inactive documents in TENANT-A (must be excluded)
            DocumentMetadataRegistryModel(
                document_id="DOC-A-FAILED",
                tenant_id="TENANT-A",
                knowledge_base_id="KB-HR-001",
                domain="HR",
                subdomain="EMPLOYEE_POLICIES",
                document_type="POLICY",
                processing_status="FAILED",
                vector_collection="tenant_a_documents",
                version=1,
                is_active=False,
                sensitivity_level="public",
                created_at=now,
                updated_at=now,
            ),
            DocumentMetadataRegistryModel(
                document_id="DOC-A-INACTIVE-KB",
                tenant_id="TENANT-A",
                knowledge_base_id="KB-LEGACY-999",
                domain="OPERATIONS",
                subdomain="SOP",
                document_type="SOP",
                processing_status="INDEXED",
                vector_collection="tenant_a_documents",
                version=1,
                is_active=False,
                sensitivity_level="public",
                created_at=now,
                updated_at=now,
            ),
            # TENANT-B isolated document (must never leak to TENANT-A)
            DocumentMetadataRegistryModel(
                document_id="DOC-B-HR-01",
                tenant_id="TENANT-B",
                knowledge_base_id="KB-B-HR-001",
                domain="HR",
                subdomain="LEAVE_MANAGEMENT",
                document_type="POLICY",
                processing_status="INDEXED",
                vector_collection="tenant_b_documents",
                version=1,
                is_active=True,
                sensitivity_level="public",
                created_at=now,
                updated_at=now,
            ),
        ])
        sess.commit()

    yield SessionLocal
    engine.dispose()
