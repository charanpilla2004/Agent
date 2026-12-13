"""Isolated SQLite + ChromaDB fixtures for Agent 8 unit, integration, security, performance & evaluation tests."""
import hashlib
from pathlib import Path
from typing import Dict, List
import chromadb
from chromadb.config import Settings as ChromaSettings
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from agents.agent_08_dense_retrieval.app.integrations.embedding_provider import Agent8EmbeddingProvider
from agents.agent_08_dense_retrieval.app.integrations.vector_store_client import VectorStoreClient
from agents.agent_08_dense_retrieval.app.services.dense_search_service import DenseRetrievalService
from agents.agent_08_dense_retrieval.app.utils.cache import TenantScopedCache
from database.models import (
    Base,
    ChunkModel,
    DocumentMetadataRegistryModel,
    DocumentModel,
    IndexJobModel,
)


def make_deterministic_test_vector(text: str, dim: int = 384) -> List[float]:
    """Deterministic unit-norm test vector using DenseEmbedder with topic anchoring for meaningful semantic tests."""
    # Blend hashed character n-grams with topic bucket boosts so related queries score cleanly offline
    vec = [0.0] * dim
    low = text.lower()
    topic_buckets = {
        0: ("leave", "vacation", "pto", "annual", "days", "sick", "maternity"),
        1: ("salary", "compensation", "executive", "bonus", "confidential"),
        2: ("security", "password", "rotation", "mfa", "encryption"),
        3: ("expense", "reimbursement", "travel", "invoice", "receipt"),
    }
    for bucket_idx, keywords in topic_buckets.items():
        if any(kw in low for kw in keywords):
            for offset in range(16):
                vec[(bucket_idx * 32 + offset) % dim] += 1.0

    # Add fine lexical fingerprint
    for token in low.split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vec[idx] += sign * 0.25

    norm = sum(v * v for v in vec) ** 0.5
    if norm <= 1e-12:
        vec[0] = 1.0
        norm = 1.0
    return [v / norm for v in vec]


class DeterministicTestEmbeddingProvider(Agent8EmbeddingProvider):
    """Test embedding provider guaranteeing offline deterministic cosine-meaningful 384-dim vectors."""

    def embed_query(self, *, text: str, model_name: str, dimensions: int, query_instruction: str = "") -> List[float]:
        return make_deterministic_test_vector(text, dim=dimensions)

    def embed_queries_batch(self, *, texts: List[str], model_name: str, dimensions: int) -> List[List[float]]:
        return [make_deterministic_test_vector(t, dim=dimensions) for t in texts]


@pytest.fixture
def isolated_env(tmp_path: Path):
    """Creates an isolated SQLite DB + isolated persistent ChromaDB populated with multi-tenant fixtures."""
    db_file = tmp_path / "agent08_test.db"
    chroma_dir = tmp_path / "chroma_test"
    chroma_dir.mkdir(parents=True, exist_ok=True)

    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    chroma_client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = chroma_client.create_collection(
        name="rag_chunks_bge_small_v1",
        metadata={"hnsw:space": "cosine", "dimension": 384},
    )

    db: Session = SessionLocal()
    try:
        # 1. Documents & Registry entries
        docs = [
            DocumentModel(
                id="DOC-A1", tenant_id="TENANT-A", file_name="hr_leave_policy_2025.pdf",
                file_size_bytes=1024, mime_type="application/pdf", file_hash="h_a1",
                raw_storage_path="/tmp/a1.pdf", status="indexed",
            ),
            DocumentModel(
                id="DOC-A2", tenant_id="TENANT-A", file_name="exec_comp_secret.pdf",
                file_size_bytes=1024, mime_type="application/pdf", file_hash="h_a2",
                raw_storage_path="/tmp/a2.pdf", status="indexed",
            ),
            DocumentModel(
                id="DOC-A3", tenant_id="TENANT-A", file_name="security_policy_v2.pdf",
                file_size_bytes=1024, mime_type="application/pdf", file_hash="h_a3",
                raw_storage_path="/tmp/a3.pdf", status="indexed",
            ),
            DocumentModel(
                id="DOC-A4", tenant_id="TENANT-A", file_name="deleted_travel.pdf",
                file_size_bytes=512, mime_type="application/pdf", file_hash="h_a4",
                raw_storage_path="/tmp/a4.pdf", status="deleted",
            ),
            DocumentModel(
                id="DOC-B1", tenant_id="TENANT-B", file_name="tenant_b_leave_rules.pdf",
                file_size_bytes=1024, mime_type="application/pdf", file_hash="h_b1",
                raw_storage_path="/tmp/b1.pdf", status="indexed",
            ),
        ]
        db.add_all(docs)

        regs = [
            DocumentMetadataRegistryModel(
                document_id="DOC-A1", tenant_id="TENANT-A", knowledge_base_id="KB-HR-001",
                domain="HR", subdomain="LEAVE_MANAGEMENT", document_type="POLICY",
                processing_status="INDEXED", vector_collection="rag_chunks_bge_small_v1",
                version=1, is_active=True, sensitivity_level="public",
                title="2025 HR Leave Policy", file_name="hr_leave_policy_2025.pdf", chunk_count=3,
            ),
            DocumentMetadataRegistryModel(
                document_id="DOC-A2", tenant_id="TENANT-A", knowledge_base_id="KB-HR-001",
                domain="HR", subdomain="COMPENSATION", document_type="POLICY",
                processing_status="INDEXED", vector_collection="rag_chunks_bge_small_v1",
                version=1, is_active=True, sensitivity_level="confidential",
                allowed_roles=["admin", "hr_admin"],
                title="Executive Compensation Policy", file_name="exec_comp_secret.pdf", chunk_count=1,
            ),
            DocumentMetadataRegistryModel(
                document_id="DOC-A3", tenant_id="TENANT-A", knowledge_base_id="KB-SEC-001",
                domain="COMPLIANCE", subdomain="SECURITY", document_type="STANDARD",
                processing_status="INDEXED", vector_collection="rag_chunks_bge_small_v1",
                version=2, is_active=True, sensitivity_level="public",
                title="Password Rotation Standard v2", file_name="security_policy_v2.pdf", chunk_count=2,
            ),
            DocumentMetadataRegistryModel(
                document_id="DOC-A4", tenant_id="TENANT-A", knowledge_base_id="KB-FIN-001",
                domain="FINANCE", subdomain="EXPENSES", document_type="POLICY",
                processing_status="DELETED", vector_collection="rag_chunks_bge_small_v1",
                version=1, is_active=False, sensitivity_level="public",
                title="Deleted Expense Policy", file_name="deleted_travel.pdf", chunk_count=1,
            ),
            DocumentMetadataRegistryModel(
                document_id="DOC-B1", tenant_id="TENANT-B", knowledge_base_id="KB-HR-B",
                domain="HR", subdomain="LEAVE_MANAGEMENT", document_type="POLICY",
                processing_status="INDEXED", vector_collection="rag_chunks_bge_small_v1",
                version=1, is_active=True, sensitivity_level="public",
                title="Tenant B Confidential Leave Rules", file_name="tenant_b_leave_rules.pdf", chunk_count=1,
            ),
        ]
        db.add_all(regs)

        db.add(
            IndexJobModel(
                job_id="IDX-A1", tenant_id="TENANT-A", document_id="DOC-A1",
                document_version=1, index_version="v1", status="COMPLETED",
                total_chunks=3, processed_chunks=3, failed_chunks=0,
                collection_name="rag_chunks_bge_small_v1", model_name="BAAI/bge-small-en-v1.5", dimension=384,
            )
        )

        # Parent & child chunks in SQLite
        db.add_all([
            ChunkModel(
                id="PAR-A1-1", document_id="DOC-A1", tenant_id="TENANT-A",
                parent_chunk_id=None, chunk_type="parent", chunk_index=0,
                content="Section 3 Annual & Sick Leave: Permanent employees receive 22 annual leave days and 12 sick leave days per calendar year. Carry forward limit is 10 days.",
                page_number=2, section_path="Section 3 > Annual & Sick Leave", content_hash="ch_par_a1_1",
            ),
            ChunkModel(
                id="CH-A1-1", document_id="DOC-A1", tenant_id="TENANT-A",
                parent_chunk_id="PAR-A1-1", chunk_type="child", chunk_index=1,
                content="Permanent employees receive 22 annual leave days per year.",
                page_number=2, section_path="Section 3 > Annual Leave", content_hash="ch_a1_1",
            ),
            ChunkModel(
                id="CH-A1-2", document_id="DOC-A1", tenant_id="TENANT-A",
                parent_chunk_id="PAR-A1-1", chunk_type="child", chunk_index=2,
                content="Employees also receive 12 paid sick leave days annually.",
                page_number=2, section_path="Section 3 > Sick Leave", content_hash="ch_a1_2",
            ),
            ChunkModel(
                id="CH-A1-ORPHAN", document_id="DOC-A1", tenant_id="TENANT-A",
                parent_chunk_id="PAR-MISSING-999", chunk_type="child", chunk_index=3,
                content="Maternity leave policy provides 26 paid weeks.",
                page_number=4, section_path="Section 5 > Maternity Leave", content_hash="ch_a1_orphan",
            ),
            ChunkModel(
                id="CH-A2-SECRET", document_id="DOC-A2", tenant_id="TENANT-A",
                parent_chunk_id=None, chunk_type="child", chunk_index=0,
                content="Executive salary bonus band is 40% confidential compensation.",
                page_number=1, section_path="Exec Bonus", content_hash="ch_a2_1",
            ),
            ChunkModel(
                id="PAR-A2-SECRET", document_id="DOC-A2", tenant_id="TENANT-A",
                parent_chunk_id=None, chunk_type="parent", chunk_index=1,
                content="CONFIDENTIAL EXECUTIVE COMPENSATION SECRET SCHEDULE",
                page_number=1, section_path="Exec Secret", content_hash="ch_par_a2",
            ),
            ChunkModel(
                id="CH-A3-V2", document_id="DOC-A3", tenant_id="TENANT-A",
                parent_chunk_id=None, chunk_type="child", chunk_index=0,
                content="Password rotation is mandatory every 90 days with MFA enabled.",
                page_number=1, section_path="Security > Password", content_hash="ch_a3_v2",
            ),
        ])
        db.commit()

        # Index chunks into ChromaDB
        chroma_records = [
            {
                "id": "PT-CH-A1-1",
                "text": "Permanent employees receive 22 annual leave days per year.",
                "meta": {
                    "chunk_id": "CH-A1-1", "parent_chunk_id": "PAR-A1-1", "document_id": "DOC-A1",
                    "tenant_id": "TENANT-A", "knowledge_base_id": "KB-HR-001", "domain": "HR",
                    "subdomain": "LEAVE_MANAGEMENT", "document_type": "POLICY",
                    "document_version": 1, "index_version": "v1", "is_active": True,
                    "page_number": 2, "section": "Section 3 > Annual Leave", "chunk_type": "child",
                    "classification": "public", "content_hash": "ch_a1_1",
                },
            },
            {
                "id": "PT-CH-A1-2",
                "text": "Employees also receive 12 paid sick leave days annually.",
                "meta": {
                    "chunk_id": "CH-A1-2", "parent_chunk_id": "PAR-A1-1", "document_id": "DOC-A1",
                    "tenant_id": "TENANT-A", "knowledge_base_id": "KB-HR-001", "domain": "HR",
                    "subdomain": "LEAVE_MANAGEMENT", "document_type": "POLICY",
                    "document_version": 1, "index_version": "v1", "is_active": True,
                    "page_number": 2, "section": "Section 3 > Sick Leave", "chunk_type": "child",
                    "classification": "public", "content_hash": "ch_a1_2",
                },
            },
            {
                "id": "PT-CH-A1-ORPHAN",
                "text": "Maternity leave policy provides 26 paid weeks.",
                "meta": {
                    "chunk_id": "CH-A1-ORPHAN", "parent_chunk_id": "PAR-MISSING-999", "document_id": "DOC-A1",
                    "tenant_id": "TENANT-A", "knowledge_base_id": "KB-HR-001", "domain": "HR",
                    "subdomain": "LEAVE_MANAGEMENT", "document_type": "POLICY",
                    "document_version": 1, "index_version": "v1", "is_active": True,
                    "page_number": 4, "section": "Section 5 > Maternity Leave", "chunk_type": "child",
                    "classification": "public", "content_hash": "ch_a1_orphan",
                },
            },
            {
                "id": "PT-CH-A2-SECRET",
                "text": "Executive salary bonus band is 40% confidential compensation.",
                "meta": {
                    "chunk_id": "CH-A2-SECRET", "document_id": "DOC-A2",
                    "tenant_id": "TENANT-A", "knowledge_base_id": "KB-HR-001", "domain": "HR",
                    "subdomain": "COMPENSATION", "document_type": "POLICY",
                    "document_version": 1, "index_version": "v1", "is_active": True,
                    "page_number": 1, "section": "Exec Bonus", "chunk_type": "child",
                    "classification": "confidential", "content_hash": "ch_a2_1",
                },
            },
            {
                "id": "PT-CH-A3-V1-OLD",
                "text": "Old password rotation was 180 days (deprecated v1).",
                "meta": {
                    "chunk_id": "CH-A3-V1", "document_id": "DOC-A3",
                    "tenant_id": "TENANT-A", "knowledge_base_id": "KB-SEC-001", "domain": "COMPLIANCE",
                    "subdomain": "SECURITY", "document_type": "STANDARD",
                    "document_version": 1, "index_version": "v1", "is_active": False,
                    "page_number": 1, "section": "Security > Password", "chunk_type": "child",
                    "classification": "public", "content_hash": "ch_a3_v1",
                },
            },
            {
                "id": "PT-CH-A3-V2",
                "text": "Password rotation is mandatory every 90 days with MFA enabled.",
                "meta": {
                    "chunk_id": "CH-A3-V2", "document_id": "DOC-A3",
                    "tenant_id": "TENANT-A", "knowledge_base_id": "KB-SEC-001", "domain": "COMPLIANCE",
                    "subdomain": "SECURITY", "document_type": "STANDARD",
                    "document_version": 2, "index_version": "v1", "is_active": True,
                    "page_number": 1, "section": "Security > Password", "chunk_type": "child",
                    "classification": "public", "content_hash": "ch_a3_v2",
                },
            },
            {
                "id": "PT-CH-A4-DELETED",
                "text": "Deleted travel expense reimbursement allowance is $100 per day.",
                "meta": {
                    "chunk_id": "CH-A4-DELETED", "document_id": "DOC-A4",
                    "tenant_id": "TENANT-A", "knowledge_base_id": "KB-FIN-001", "domain": "FINANCE",
                    "subdomain": "EXPENSES", "document_type": "POLICY",
                    "document_version": 1, "index_version": "v1", "is_active": True,
                    "page_number": 1, "section": "Expenses", "chunk_type": "child",
                    "classification": "public", "content_hash": "ch_a4_del",
                },
            },
            {
                "id": "PT-CH-B1",
                "text": "Tenant B annual leave policy offers 30 vacation days.",
                "meta": {
                    "chunk_id": "CH-B1", "document_id": "DOC-B1",
                    "tenant_id": "TENANT-B", "knowledge_base_id": "KB-HR-B", "domain": "HR",
                    "subdomain": "LEAVE_MANAGEMENT", "document_type": "POLICY",
                    "document_version": 1, "index_version": "v1", "is_active": True,
                    "page_number": 1, "section": "Tenant B Leave", "chunk_type": "child",
                    "classification": "public", "content_hash": "ch_b1",
                },
            },
        ]

        collection.upsert(
            ids=[r["id"] for r in chroma_records],
            documents=[r["text"] for r in chroma_records],
            embeddings=[make_deterministic_test_vector(r["text"]) for r in chroma_records],
            metadatas=[r["meta"] for r in chroma_records],
        )

        vec_client = VectorStoreClient(chroma_client=chroma_client)
        emb_provider = DeterministicTestEmbeddingProvider()
        svc = DenseRetrievalService(
            vector_client=vec_client,
            embedding_provider=emb_provider,
            embedding_cache=TenantScopedCache(ttl_seconds=300),
            search_cache=TenantScopedCache(ttl_seconds=300),
        )

        yield {
            "db": db,
            "SessionLocal": SessionLocal,
            "chroma_client": chroma_client,
            "collection": collection,
            "vector_client": vec_client,
            "embedding_provider": emb_provider,
            "service": svc,
            "tmp_path": tmp_path,
        }
    finally:
        db.close()
        engine.dispose()
