"""Isolated SQLite + Lexical BM25 Index Fixtures for Agent 9 Tests."""
from pathlib import Path
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from agents.agent_08_dense_retrieval.app.utils.cache import TenantScopedCache
from agents.agent_09_sparse_retrieval.app.api.schemas.index_schema import SparseChunkInput, SparseIndexRequest
from agents.agent_09_sparse_retrieval.app.nlp.terminology import TerminologyManager
from agents.agent_09_sparse_retrieval.app.services.lexical_indexer import LexicalIndexerService
from agents.agent_09_sparse_retrieval.app.services.sparse_search_service import SparseRetrievalService
from database.models import Base, DocumentMetadataRegistryModel, DocumentModel


@pytest.fixture
def sparse_env(tmp_path: Path):
    db_file = tmp_path / "agent09_test.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    db: Session = SessionLocal()

    try:
        # Registry + Documents for Agent 6/9 tenant ACL validation
        db.add_all([
            DocumentModel(
                id="DOC-L1", tenant_id="TENANT-A", file_name="employment_contract.pdf",
                file_size_bytes=2048, mime_type="application/pdf", file_hash="hl1",
                raw_storage_path="/tmp/l1.pdf", status="indexed",
            ),
            DocumentModel(
                id="DOC-FIN-1", tenant_id="TENANT-A", file_name="finance_invoices_2026.pdf",
                file_size_bytes=2048, mime_type="application/pdf", file_hash="hf1",
                raw_storage_path="/tmp/f1.pdf", status="indexed",
            ),
            DocumentModel(
                id="DOC-CONF-1", tenant_id="TENANT-A", file_name="exec_salary_confidential.pdf",
                file_size_bytes=1024, mime_type="application/pdf", file_hash="hc1",
                raw_storage_path="/tmp/c1.pdf", status="indexed",
            ),
            DocumentModel(
                id="DOC-B1", tenant_id="TENANT-B", file_name="tenant_b_clauses.pdf",
                file_size_bytes=1024, mime_type="application/pdf", file_hash="hb1",
                raw_storage_path="/tmp/b1.pdf", status="indexed",
            ),
        ])
        db.add_all([
            DocumentMetadataRegistryModel(
                document_id="DOC-L1", tenant_id="TENANT-A", knowledge_base_id="KB-LEGAL-001",
                domain="LEGAL", subdomain="CONTRACTS", document_type="CONTRACT",
                processing_status="INDEXED", version=1, is_active=True, sensitivity_level="public",
                title="Master Employment Agreement", file_name="employment_contract.pdf", chunk_count=5,
            ),
            DocumentMetadataRegistryModel(
                document_id="DOC-FIN-1", tenant_id="TENANT-A", knowledge_base_id="KB-FIN-001",
                domain="FINANCE", subdomain="INVOICES", document_type="LEDGER",
                processing_status="INDEXED", version=1, is_active=True, sensitivity_level="public",
                title="2026 Finance Invoice Register", file_name="finance_invoices_2026.pdf", chunk_count=3,
            ),
            DocumentMetadataRegistryModel(
                document_id="DOC-CONF-1", tenant_id="TENANT-A", knowledge_base_id="KB-LEGAL-001",
                domain="HR", subdomain="COMPENSATION", document_type="POLICY",
                processing_status="INDEXED", version=1, is_active=True, sensitivity_level="confidential",
                allowed_roles=["admin", "hr_admin"],
                title="Confidential Executive Payout", file_name="exec_salary_confidential.pdf", chunk_count=1,
            ),
            DocumentMetadataRegistryModel(
                document_id="DOC-B1", tenant_id="TENANT-B", knowledge_base_id="KB-B-001",
                domain="LEGAL", subdomain="CONTRACTS", document_type="CONTRACT",
                processing_status="INDEXED", version=1, is_active=True, sensitivity_level="public",
                title="Tenant B Agreement", file_name="tenant_b_clauses.pdf", chunk_count=1,
            ),
        ])
        db.commit()

        # Index chunks via production LexicalIndexerService
        LexicalIndexerService.index_document(
            db,
            SparseIndexRequest(
                tenant_id="TENANT-A",
                document_id="DOC-L1",
                document_version=1,
                chunks=[
                    SparseChunkInput(
                        chunk_id="CH-7-2", parent_chunk_id="PAR-7", document_id="DOC-L1", tenant_id="TENANT-A",
                        knowledge_base_id="KB-LEGAL-001", domain="LEGAL", document_type="CONTRACT",
                        title="Master Employment Agreement", section_heading="Clause 7.2 Termination Notice",
                        keywords=["termination", "notice", "clause"],
                        body="Under Clause 7.2 employees may resign without prior approval upon giving 60 days notice.",
                        page_number=2,
                    ),
                    SparseChunkInput(
                        chunk_id="CH-7-20", parent_chunk_id="PAR-7", document_id="DOC-L1", tenant_id="TENANT-A",
                        knowledge_base_id="KB-LEGAL-001", domain="LEGAL", document_type="CONTRACT",
                        title="Master Employment Agreement", section_heading="Clause 7.20 Severance Obligations",
                        keywords=["severance", "clause"],
                        body="Clause 7.20 governs severance payouts following restructuring.",
                        page_number=5,
                    ),
                    SparseChunkInput(
                        chunk_id="CH-7-2-1", parent_chunk_id="PAR-7", document_id="DOC-L1", tenant_id="TENANT-A",
                        knowledge_base_id="KB-LEGAL-001", domain="LEGAL", document_type="CONTRACT",
                        title="Master Employment Agreement", section_heading="Clause 7.2.1 Garden Leave Exception",
                        keywords=["garden leave", "exception"],
                        body="Clause 7.2.1 specifies that garden leave cannot exceed 30 days except with written waiver.",
                        page_number=3,
                    ),
                    SparseChunkInput(
                        chunk_id="CH-EMP-001", parent_chunk_id="PAR-EMP", document_id="DOC-L1", tenant_id="TENANT-A",
                        knowledge_base_id="KB-LEGAL-001", domain="HR", document_type="CONTRACT",
                        title="Employee Schedule", section_heading="Section 10(2) Key Personnel",
                        keywords=["employee", "annual leave carry forward"],
                        body="Employee EMP-001 John Smith receives annual leave carry forward up to 15 days under /api/v1/chat/messages portal guide.",
                        page_number=4,
                    ),
                    SparseChunkInput(
                        chunk_id="CH-EMP-1", parent_chunk_id="PAR-EMP", document_id="DOC-L1", tenant_id="TENANT-A",
                        knowledge_base_id="KB-LEGAL-001", domain="HR", document_type="CONTRACT",
                        title="Contractor Schedule", section_heading="Contractor Assignment",
                        keywords=["contractor"],
                        body="Contractor EMP-1 Jon Smyth assignment renewed effective 2026-05-04 without PTO benefits.",
                        page_number=6,
                    ),
                ],
            ),
        )

        LexicalIndexerService.index_document(
            db,
            SparseIndexRequest(
                tenant_id="TENANT-A",
                document_id="DOC-FIN-1",
                document_version=1,
                chunks=[
                    SparseChunkInput(
                        chunk_id="CH-INV-INR", document_id="DOC-FIN-1", tenant_id="TENANT-A",
                        knowledge_base_id="KB-FIN-001", domain="FINANCE", document_type="LEDGER",
                        title="2026 Finance Invoice Register", section_heading="Domestic Invoices",
                        keywords=["invoice", "gstin", "inr"],
                        body="Invoice INV-2026-001 under GSTIN 27AABCU9603R1ZM total ₹50,000 INR paid on 18/05/2026 for SKU-8842-XL v2.4.1.",
                        page_number=1,
                    ),
                    SparseChunkInput(
                        chunk_id="CH-INV-USD", document_id="DOC-FIN-1", tenant_id="TENANT-A",
                        knowledge_base_id="KB-FIN-001", domain="FINANCE", document_type="LEDGER",
                        title="2026 Finance Invoice Register", section_heading="US Vendor Invoices",
                        keywords=["invoice", "usd"],
                        body="Invoice INV-2026-002 total $50,000 USD cleared cleanly.",
                        page_number=2,
                    ),
                ],
            ),
        )

        LexicalIndexerService.index_document(
            db,
            SparseIndexRequest(
                tenant_id="TENANT-A",
                document_id="DOC-CONF-1",
                document_version=1,
                chunks=[
                    SparseChunkInput(
                        chunk_id="CH-CONF-1", document_id="DOC-CONF-1", tenant_id="TENANT-A",
                        knowledge_base_id="KB-LEGAL-001", domain="HR", document_type="POLICY",
                        sensitivity_level="confidential", allowed_roles=["admin", "hr_admin"],
                        title="Confidential Executive Payout", section_heading="Clause 7.2 Executive Override",
                        body="Confidential bonus under Clause 7.2 for EMP-1024 equals ₹2.5 Cr INR.",
                        page_number=1,
                    )
                ],
            ),
        )

        LexicalIndexerService.index_document(
            db,
            SparseIndexRequest(
                tenant_id="TENANT-B",
                document_id="DOC-B1",
                document_version=1,
                chunks=[
                    SparseChunkInput(
                        chunk_id="CH-B1", document_id="DOC-B1", tenant_id="TENANT-B",
                        knowledge_base_id="KB-B-001", domain="LEGAL", document_type="CONTRACT",
                        title="Tenant B Clause 7.2 Secret", section_heading="Clause 7.2",
                        body="Tenant B EMP-001 secret salary agreement INV-2026-001.",
                        page_number=1,
                    )
                ],
            ),
        )

        svc = SparseRetrievalService(
            cache=TenantScopedCache(ttl_seconds=300),
            terminology_manager=TerminologyManager(
                tenant_synonyms={"TENANT-A": {"relocation": ["mobility allowance"]}}
            ),
        )
        yield {"db": db, "SessionLocal": SessionLocal, "service": svc, "tmp_path": tmp_path}
    finally:
        db.close()
        engine.dispose()
