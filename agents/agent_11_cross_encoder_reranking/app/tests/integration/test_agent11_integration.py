"""Integration Tests: Offline Graceful Fallback, Full Agents 7->8+9->10->11->ChatOrchestrator, Benchmark & FastAPI."""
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
from agents.agent_08_dense_retrieval.app.integrations.vector_store_client import VectorStoreClient
from agents.agent_08_dense_retrieval.app.services.dense_search_service import DenseRetrievalService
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
from agents.agent_10_hybrid_retrieval_fusion.interface import Agent10Interface
from agents.agent_11_cross_encoder_reranking.app.api.health import router as a11_health_router
from agents.agent_11_cross_encoder_reranking.app.api.routes import get_reranker_service, router as a11_router
from agents.agent_11_cross_encoder_reranking.app.evaluation.benchmark import RerankBenchmark
from agents.agent_11_cross_encoder_reranking.app.evaluation.dataset_loader import LabeledRerankCase
from agents.agent_11_cross_encoder_reranking.app.evaluation.model_comparison import ModelComparator
from agents.agent_11_cross_encoder_reranking.app.infrastructure.model_loader import ModelLoader
from agents.agent_11_cross_encoder_reranking.app.models.bge_reranker import BGEReranker
from agents.agent_11_cross_encoder_reranking.app.models.model_registry import ModelRegistry
from agents.agent_11_cross_encoder_reranking.app.schemas.input_schema import (
    RerankCandidateInput,
    RerankConfigInput,
    RerankRequest,
)
from agents.agent_11_cross_encoder_reranking.app.schemas.output_schema import AgentStatus, RerankingOutcomeStatus
from agents.agent_11_cross_encoder_reranking.app.services.reranker_service import RerankerService
from agents.agent_11_cross_encoder_reranking.app.tests.unit.test_agent11_unit import _create_tiny_local_pytorch_reranker
from agents.agent_11_cross_encoder_reranking.interface import Agent11Interface
from database.models import Base, DocumentMetadataRegistryModel, DocumentModel
from multi_agent_rag.services.agent_01_document_ingestion.app.core.chat_orchestrator import ChatOrchestrator


def test_integration_offline_unavailable_model_falls_back_to_fusion_without_fabricating_scores():
    # Default Service with LOCAL_FILES_ONLY=True & no downloaded BGE/MiniLM reranker weights
    svc = RerankerService()
    req = RerankRequest(
        request_id="REQ-OFFLINE-FB",
        tenant_id="TENANT-A",
        original_query="maternity leave policy",
        candidates=[
            RerankCandidateInput(
                chunk_id="CH-1", document_id="DOC-1", tenant_id="TENANT-A",
                text="Maternity leave gives 26 weeks.", fusion_rank=1, fusion_score=0.88,
            ),
            RerankCandidateInput(
                chunk_id="CH-2", document_id="DOC-1", tenant_id="TENANT-A",
                text="Annual leave gives 22 days.", fusion_rank=2, fusion_score=0.51,
            ),
        ],
    )
    resp = svc.rerank(req, verified_tenant_id="TENANT-A")
    assert resp.status == AgentStatus.DEGRADED
    assert resp.reranking_status == RerankingOutcomeStatus.FALLBACK_TO_FUSION
    assert resp.statistics.fallback_used is True
    assert [r.chunk_id for r in resp.results] == ["CH-1", "CH-2"]
    # NEVER fabricates reranker scores on fallback!
    assert resp.results[0].reranking.score_computed is False
    assert resp.results[0].reranking.raw_score is None
    assert resp.results[0].original_scores.fusion_score == 0.88


def test_integration_end_to_end_agent7_8_9_10_11_orchestrator_benchmark_and_api(tmp_path: Path):
    model_dir, spec = _create_tiny_local_pytorch_reranker(tmp_path)
    runner = BGEReranker(spec, device="cpu", local_files_only=True, model_path_override=str(model_dir))
    runner.load_model()
    reg = ModelRegistry()
    reg.register_spec(spec)
    loader = ModelLoader()
    loader.register_instance(spec, runner)
    rerank_svc = RerankerService(registry=reg, model_loader=loader)

    # Setup isolated SQLite + ChromaDB + BM25 for E2E Agents 6->11
    db_file = tmp_path / "e2e_11.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine, autocommit=False, autoflush=False)()
    chroma_client = chromadb.PersistentClient(path=str(tmp_path / "chroma"), settings=ChromaSettings(anonymized_telemetry=False))
    col = chroma_client.create_collection(name="rag_chunks_bge_small_v1", metadata={"hnsw:space": "cosine", "dimension": 384})

    try:
        db.add(
            DocumentModel(
                id="DOC-HR-1", tenant_id="TENANT-A", file_name="handbook.pdf",
                file_size_bytes=1024, mime_type="application/pdf", file_hash="hh",
                raw_storage_path="/tmp/hb.pdf", status="indexed",
            )
        )
        db.add(
            DocumentMetadataRegistryModel(
                document_id="DOC-HR-1", tenant_id="TENANT-A", knowledge_base_id="KB-HR-001",
                domain="HR", subdomain="LEAVE_MANAGEMENT", document_type="POLICY",
                processing_status="INDEXED", vector_collection="rag_chunks_bge_small_v1",
                version=1, is_active=True, sensitivity_level="public",
                title="Employee Handbook", file_name="handbook.pdf", chunk_count=1,
            )
        )
        db.commit()

        txt = "Clause 7.2 guarantees 26 weeks paid maternity leave for eligible employees."
        col.upsert(
            ids=["PT-HR-1"], documents=[txt], embeddings=[make_deterministic_test_vector(txt)],
            metadatas=[{"chunk_id": "CH-HR-1", "document_id": "DOC-HR-1", "tenant_id": "TENANT-A", "knowledge_base_id": "KB-HR-001", "document_version": 1, "index_version": "v1", "is_active": True, "page_number": 12, "classification": "public"}],
        )
        LexicalIndexerService.index_document(
            db,
            SparseIndexRequest(
                tenant_id="TENANT-A", document_id="DOC-HR-1", document_version=1,
                chunks=[SparseChunkInput(chunk_id="CH-HR-1", document_id="DOC-HR-1", tenant_id="TENANT-A", knowledge_base_id="KB-HR-001", title="Employee Handbook", section_heading="Clause 7.2 Maternity Leave", body=txt, page_number=12)],
            ),
        )

        q_text = "What does Clause 7.2 say about maternity leave?"
        validated = ValidatedQuery(
            request_id="REQ-E2E-11", trace_id="trace-e2e-11",
            traceparent="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            tenant_id="TENANT-A", user_id="U1", user_role="user",
            conversation_id="C1", session_id="S1",
            original_query=q_text, normalized_query=q_text,
            language="en", language_name="English", language_status="SUPPORTED",
            received_at="2026-12-13T09:00:00Z",
            metadata=ValidatedQueryMetadata(query_char_length=len(q_text), normalized_char_length=len(q_text), query_token_count=len(q_text.split())),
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
        a10 = Agent10Interface.fuse_from_upstream(validated_query=validated, routing_plan=a6, transformation_plan=a7, dense_response=a8, sparse_response=a9)
        a11 = Agent11Interface.rerank_from_upstream(validated_query=validated, fusion_response=a10, routing_plan=a6, transformation_plan=a7, service=rerank_svc)

        assert a11.status == AgentStatus.SUCCESS
        assert a11.results[0].chunk_id == "CH-HR-1"
        assert a11.results[0].original_scores.fusion_score > 0
        assert a11.results[0].reranking.raw_score is not None

        chat_out = ChatOrchestrator().process_chat(
            message=q_text, tenant_id="TENANT-A",
            execution_plan=a6, transformation_plan=a7,
            retrieval_plan=a8, sparse_plan=a9, fusion_plan=a10, rerank_plan=a11,
        )
        assert "agent_11_cross_encoder_reranking" in [s["agent_id"] for s in chat_out["orchestration_trace"]]

        # Benchmark + Comparison harness execution
        dataset = [
            LabeledRerankCase(
                case_id="B1", tenant_id="TENANT-A", original_query=q_text,
                candidates=[RerankCandidateInput(chunk_id="CH-HR-1", document_id="DOC-HR-1", tenant_id="TENANT-A", text=txt, fusion_rank=1, fusion_score=0.9)],
                relevant_chunk_ids={"CH-HR-1"},
            )
        ]
        comp = ModelComparator.compare(rerank_svc, dataset, [RerankConfigInput(batch_size=4, top_n=1)], top_k=1)
        assert comp[0]["benchmark"]["agent11_reranked"]["recall@1"] == 1.0

        # Async FastAPI endpoints test
        test_app = FastAPI()
        test_app.include_router(a11_health_router, prefix="/api/v1")
        test_app.include_router(a11_router, prefix="/api/v1")
        test_app.dependency_overrides[require_authenticated_identity] = lambda: AuthenticatedIdentity(
            user_id="U1", username="u1", tenant_id="TENANT-A", role="user"
        )
        test_app.dependency_overrides[get_reranker_service] = lambda: rerank_svc

        client = TestClient(test_app)
        assert client.get("/api/v1/agent-11/health").json()["status"] == "healthy"
        assert client.get("/api/v1/agent-11/models").status_code == 200
        post_resp = client.post(
            "/api/v1/agent-11/rerank",
            json={
                "request_id": "REQ-HTTP-11",
                "tenant_id": "TENANT-A",
                "original_query": "maternity leave",
                "candidates": [{"chunk_id": "CH-HR-1", "document_id": "DOC-HR-1", "tenant_id": "TENANT-A", "text": txt, "fusion_rank": 1, "fusion_score": 0.9}],
            },
        )
        assert post_resp.status_code == 200 and post_resp.json()["status"] == "SUCCESS"
    finally:
        db.close()
        engine.dispose()
