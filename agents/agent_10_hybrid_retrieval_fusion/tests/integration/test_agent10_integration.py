"""Integration Tests: Agents 07 -> 08 + 09 -> 10 Hybrid Fusion -> ChatOrchestrator & FastAPI Endpoints."""
from pathlib import Path
import chromadb
from chromadb.config import Settings as ChromaSettings
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import require_authenticated_identity
from agents.agent_05_query_intake_validation.app.schemas.validated_query import ValidatedQuery, ValidatedQueryMetadata
from agents.agent_06_query_intent_routing.interface import Agent06Interface
from agents.agent_07_query_transformation_decomposition.interface import Agent07Interface
from agents.agent_08_dense_retrieval.app.services.dense_search_service import DenseRetrievalService
from agents.agent_08_dense_retrieval.app.integrations.vector_store_client import VectorStoreClient
from agents.agent_08_dense_retrieval.app.utils.cache import TenantScopedCache
from agents.agent_08_dense_retrieval.interface import Agent08Interface
from agents.agent_08_dense_retrieval.tests.conftest import (
    DeterministicTestEmbeddingProvider,
    make_deterministic_test_vector,
)
from agents.agent_09_sparse_retrieval.app.api.schemas.index_schema import SparseChunkInput, SparseIndexRequest
from agents.agent_09_sparse_retrieval.app.services.lexical_indexer import LexicalIndexerService
from agents.agent_09_sparse_retrieval.app.services.sparse_search_service import SparseRetrievalService
from agents.agent_09_sparse_retrieval.interface import Agent09Interface
from agents.agent_10_hybrid_retrieval_fusion.app.api.routes.fusion_routes import router as fusion_router
from agents.agent_10_hybrid_retrieval_fusion.app.api.routes.health_routes import router as health_router
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_response import FusionStatus
from agents.agent_10_hybrid_retrieval_fusion.interface import Agent10Interface
from database.models import Base, DocumentMetadataRegistryModel, DocumentModel
from multi_agent_rag.services.agent_01_document_ingestion.app.core.chat_orchestrator import ChatOrchestrator


def test_integration_full_pipeline_agent7_agent8_agent9_agent10_and_orchestrator(tmp_path: Path):
    db_file = tmp_path / "a10_int.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine, autocommit=False, autoflush=False)()

    chroma_dir = tmp_path / "chroma_a10"
    chroma_client = chromadb.PersistentClient(path=str(chroma_dir), settings=ChromaSettings(anonymized_telemetry=False))
    col = chroma_client.create_collection(name="rag_chunks_bge_small_v1", metadata={"hnsw:space": "cosine", "dimension": 384})

    try:
        db.add(
            DocumentModel(
                id="DOC-HYB-1", tenant_id="TENANT-A", file_name="hr_leave_clause.pdf",
                file_size_bytes=1024, mime_type="application/pdf", file_hash="hh1",
                raw_storage_path="/tmp/h1.pdf", status="indexed",
            )
        )
        db.add(
            DocumentMetadataRegistryModel(
                document_id="DOC-HYB-1", tenant_id="TENANT-A", knowledge_base_id="KB-HR-001",
                domain="HR", subdomain="LEAVE_MANAGEMENT", document_type="POLICY",
                processing_status="INDEXED", vector_collection="rag_chunks_bge_small_v1",
                version=1, is_active=True, sensitivity_level="public",
                title="HR Leave & Notice Policy", file_name="hr_leave_clause.pdf", chunk_count=2,
            )
        )
        db.commit()

        chunks_text = {
            "CH-BOTH": "Under Clause 7.2 permanent employees receive 22 annual leave days per year.",
            "CH-SPARSE-ONLY": "Special sabbatical code EMP-9921 carries special conditions.",
        }
        col.upsert(
            ids=["PT-1", "PT-2"],
            documents=[chunks_text["CH-BOTH"], chunks_text["CH-SPARSE-ONLY"]],
            embeddings=[make_deterministic_test_vector(chunks_text["CH-BOTH"]), make_deterministic_test_vector(chunks_text["CH-SPARSE-ONLY"])],
            metadatas=[
                {"chunk_id": "CH-BOTH", "document_id": "DOC-HYB-1", "tenant_id": "TENANT-A", "knowledge_base_id": "KB-HR-001", "document_version": 1, "index_version": "v1", "is_active": True, "page_number": 1, "classification": "public"},
                {"chunk_id": "CH-SPARSE-ONLY", "document_id": "DOC-HYB-1", "tenant_id": "TENANT-A", "knowledge_base_id": "KB-HR-001", "document_version": 1, "index_version": "v1", "is_active": True, "page_number": 2, "classification": "public"},
            ],
        )
        LexicalIndexerService.index_document(
            db,
            SparseIndexRequest(
                tenant_id="TENANT-A",
                document_id="DOC-HYB-1",
                document_version=1,
                chunks=[
                    SparseChunkInput(
                        chunk_id="CH-BOTH", document_id="DOC-HYB-1", tenant_id="TENANT-A",
                        knowledge_base_id="KB-HR-001", domain="HR", title="HR Leave Policy",
                        section_heading="Clause 7.2 Annual Leave", body=chunks_text["CH-BOTH"], page_number=1,
                    ),
                    SparseChunkInput(
                        chunk_id="CH-SPARSE-ONLY", document_id="DOC-HYB-1", tenant_id="TENANT-A",
                        knowledge_base_id="KB-HR-001", domain="HR", title="HR Sabbatical",
                        section_heading="EMP-9921", body=chunks_text["CH-SPARSE-ONLY"], page_number=2,
                    ),
                ],
            ),
        )

        q_text = "What does Clause 7.2 say about annual leave days?"
        validated = ValidatedQuery(
            request_id="REQ-FUS-E2E",
            trace_id="trace-fus-e2e",
            traceparent="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            tenant_id="TENANT-A",
            user_id="U1",
            user_role="user",
            conversation_id="CONV-1",
            session_id="SESS-1",
            original_query=q_text,
            normalized_query=q_text,
            language="en",
            language_name="English",
            language_status="SUPPORTED",
            received_at="2026-12-13T09:00:00Z",
            metadata=ValidatedQueryMetadata(
                query_char_length=len(q_text),
                normalized_char_length=len(q_text),
                query_token_count=len(q_text.split()),
            ),
        )

        dense_svc = DenseRetrievalService(
            vector_client=VectorStoreClient(chroma_client=chroma_client),
            embedding_provider=DeterministicTestEmbeddingProvider(),
            embedding_cache=TenantScopedCache(ttl_seconds=300),
            search_cache=TenantScopedCache(ttl_seconds=300),
        )
        sparse_svc = SparseRetrievalService(cache=TenantScopedCache(ttl_seconds=300))

        a6 = Agent06Interface.plan_from_validated_query(validated, db_session=db)
        a7 = Agent07Interface.transform_from_upstream(validated_query=validated, routing_plan=a6, db_session=db)
        a8 = Agent08Interface.retrieve_from_upstream(validated_query=validated, routing_plan=a6, transformation_plan=a7, db_session=db, service=dense_svc)
        a9 = Agent09Interface.retrieve_from_upstream(validated_query=validated, routing_plan=a6, transformation_plan=a7, db_session=db, service=sparse_svc)
        a10 = Agent10Interface.fuse_from_upstream(
            validated_query=validated, routing_plan=a6, transformation_plan=a7, dense_response=a8, sparse_response=a9
        )

        assert a10.status == FusionStatus.SUCCESS
        assert a10.candidates[0].chunk_id == "CH-BOTH"
        assert set(a10.candidates[0].retrieval_sources) == {"dense", "sparse"}
        assert a10.fusion_metadata.overlap_candidates >= 1

        # Verify seamless handoff to ChatOrchestrator
        orch = ChatOrchestrator()
        chat_res = orch.process_chat(
            message=q_text,
            tenant_id="TENANT-A",
            execution_plan=a6,
            transformation_plan=a7,
            retrieval_plan=a8,
            sparse_plan=a9,
            fusion_plan=a10,
        )
        trace_ids = [s["agent_id"] for s in chat_res["orchestration_trace"]]
        assert "agent_08_dense_retrieval" in trace_ids
        assert "agent_09_sparse_retrieval" in trace_ids
        assert "agent_10_hybrid_retrieval_fusion" in trace_ids
        assert chat_res["sources"]

        # Verify FastAPI /agent-10 endpoints
        test_app = FastAPI()
        test_app.include_router(health_router, prefix="/api/v1")
        test_app.include_router(fusion_router, prefix="/api/v1")
        test_app.dependency_overrides[require_authenticated_identity] = lambda: AuthenticatedIdentity(
            user_id="U1", username="u1", tenant_id="TENANT-A", role="user"
        )
        client = TestClient(test_app)
        assert client.get("/api/v1/agent-10/health").json()["status"] == "healthy"
        assert client.get("/api/v1/agent-10/ready").json()["ready"] is True
        assert client.get("/api/v1/agent-10/config").status_code == 200
        post_res = client.post(
            "/api/v1/agent-10/fusion",
            json={
                "request_id": "REQ-API-FUSION",
                "tenant_id": "TENANT-A",
                "original_query": "annual leave",
                "dense_results": [
                    {"chunk_id": "C1", "document_id": "D1", "tenant_id": "TENANT-A", "query_id": "Q1", "retriever": "dense", "original_rank": 1, "original_score": 0.9, "retrieval_execution_id": "E1", "text": "leave"}
                ],
                "sparse_results": [
                    {"chunk_id": "C1", "document_id": "D1", "tenant_id": "TENANT-A", "query_id": "Q1", "retriever": "sparse", "original_rank": 1, "original_score": 11.2, "retrieval_execution_id": "E2", "text": "leave"}
                ],
            },
        )
        assert post_res.status_code == 200
        assert post_res.json()["candidates"][0]["final_rank"] == 1
    finally:
        db.close()
        engine.dispose()
