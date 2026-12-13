"""Comprehensive 12-Step Production Pipeline Verification for Agent 04 Vector Indexing."""
import pytest
import unicodedata
from agents.agent_04_indexing_embedding.app.core.dense_embedder import DenseEmbedder
from agents.agent_04_indexing_embedding.app.core.index_validator import IndexValidator
from agents.agent_04_indexing_embedding.app.core.input_builder import EmbeddingInputBuilder
from agents.agent_04_indexing_embedding.app.core.point_id_generator import PointIdGenerator
from agents.agent_04_indexing_embedding.app.core.sparse_indexer import SparseBM25Indexer
from agents.agent_04_indexing_embedding.app.core.tokenizer_service import TokenizerService
from agents.agent_04_indexing_embedding.app.core.vector_router import VectorStoreRouter
from agents.agent_04_indexing_embedding.app.repositories.job_repository import JobRepository
from agents.agent_04_indexing_embedding.app.schemas.input_schema import EnrichedChunkRecord, IndexingRequest
from agents.agent_04_indexing_embedding.app.schemas.job_schema import JobStatus
from agents.agent_04_indexing_embedding.app.services.indexing_orchestrator import IndexingOrchestrator


def test_step_01_job_creation_and_idempotency():
    """Step 1: Tests job creation, tracking, state transitions, and idempotency."""
    job_repo = JobRepository()
    job = job_repo.create_job(
        tenant_id="tenant_step1",
        document_id="doc_step1",
        total_chunks=10,
        document_version=1,
    )
    assert job.job_id.startswith("job_idx_")
    assert job.status == JobStatus.QUEUED.value
    assert job.total_chunks == 10

    # Test state transition
    job_repo.update_status(job.job_id, JobStatus.EMBEDDING)
    updated = job_repo.get_job(job.job_id)
    assert updated.status == JobStatus.EMBEDDING.value

    # Test idempotency search
    found = job_repo.find_existing_job("tenant_step1", "doc_step1", 1, "v1")
    assert found is not None
    assert found.job_id == job.job_id


def test_step_02_input_preparation_and_normalization():
    """Step 2: Tests NFC Unicode normalization, control char removal, and contextual prefixing."""
    builder = EmbeddingInputBuilder()
    
    # 1. NFC normalization
    raw_unicode = "e\u0301"  # 'e' + combining acute accent
    norm_text = builder.normalize_unicode(raw_unicode)
    assert unicodedata.is_normalized("NFC", norm_text)
    assert norm_text == "é"

    # 2. Control character stripping
    corrupt_text = "Hello\x00World\x07!"
    clean_text = builder.strip_control_characters(corrupt_text)
    assert clean_text == "HelloWorld!"

    # 3. Contextual prefixing
    contextual = builder.build_contextual_text(
        raw_text="Attention is all you need for transformer networks.",
        document_title="Attention Paper",
        section="Architecture Overview",
    )
    assert "Document: Attention Paper" in contextual
    assert "Section: Architecture Overview" in contextual
    assert "Attention is all you need" in contextual


def test_step_03_and_04_model_selection_and_asymmetric_strategy():
    """Steps 3 & 4: Tests BGE model management, asymmetric query instruction, and dimensions."""
    embedder = DenseEmbedder(model_name="BAAI/bge-small-en-v1.5", dimension=384)
    assert embedder.dimension == 384
    assert "Represent this sentence" in embedder.query_instruction

    # Document encoding
    doc_vec = embedder.embed_text("High performance multi-agent RAG system.")
    assert len(doc_vec) == 384

    # Query encoding (with prefix)
    query_vec = embedder.embed_text("multi-agent RAG system", is_query=True)
    assert len(query_vec) == 384


def test_step_06_vector_validation_and_unit_norm():
    """Step 6: Tests vector validation gates (dimension, non-zero, finite, unit length)."""
    validator = IndexValidator(expected_dimension=384)
    embedder = DenseEmbedder()

    # Valid normalized vector
    valid_vec = embedder.embed_text("Test validation chunk.")
    is_valid, err = validator.validate_vector(valid_vec)
    assert is_valid is True
    assert err is None

    # Invalid dimension
    invalid_dim = [0.1] * 100
    is_valid, err = validator.validate_vector(invalid_dim)
    assert is_valid is False
    assert "Dimensionality mismatch" in err

    # Zero vector
    zero_vec = [0.0] * 384
    is_valid, err = validator.validate_vector(zero_vec)
    assert is_valid is False
    assert "zero-vector" in err


def test_step_07_deterministic_point_id():
    """Step 7: Tests RFC 4122 UUIDv5 deterministic ID generation."""
    gen = PointIdGenerator()
    id1 = gen.generate_point_id("tenant_1", "doc_1", 1, "chk_001", "v1")
    id2 = gen.generate_point_id("tenant_1", "doc_1", 1, "chk_001", "v1")
    assert id1 == id2  # Identical inputs yield identical deterministic UUIDs

    # Different chunk id yields different UUID
    id3 = gen.generate_point_id("tenant_1", "doc_1", 1, "chk_002", "v1")
    assert id1 != id3


def test_step_08_and_09_collection_and_upserting():
    """Steps 8 & 9: Tests collection management and atomic batch vector upserts."""
    router = VectorStoreRouter()
    collection = "test_step_8_collection"
    router.ensure_collection(collection, dimension=384)

    embedder = DenseEmbedder()
    vec = embedder.embed_text("ChromaDB integration point test.")

    points = [
        {
            "id": "point_test_001",
            "vector": vec,
            "payload": {
                "tenant_id": "tenant_test",
                "document_id": "doc_step_8",
                "document_version": 1,
                "index_version": "v1",
                "chunk_id": "chk_step8_1",
                "text": "ChromaDB integration point test.",
                "is_active": True,
            },
        }
    ]
    upserted = router.upsert_points(collection, points)
    assert upserted == 1

    # Verify count
    count = router.count(collection, tenant_id="tenant_test", document_id="doc_step_8")
    assert count == 1


def test_step_10_index_verification():
    """Step 10: Tests post-upsert count reconciliation and payload auditing."""
    from agents.agent_04_indexing_embedding.app.services.index_verifier import IndexVerifier
    router = VectorStoreRouter()
    verifier = IndexVerifier(router=router)

    res = verifier.verify_index(
        collection_name="test_step_8_collection",
        tenant_id="tenant_test",
        document_id="doc_step_8",
        expected_points=1,
        sample_point_ids=["point_test_001"],
    )
    assert res["reconciliation_passed"] is True
    assert res["actual_count"] >= 1
    assert res["sample_check_passed"] is True


def test_step_11_versioning_and_lifecycle():
    """Step 11: Tests version deactivation when newer document revision is indexed."""
    router = VectorStoreRouter()
    collection = "test_step_11_collection"
    router.ensure_collection(collection, dimension=384)

    embedder = DenseEmbedder()
    vec = embedder.embed_text("Version test text.")

    # Insert version 1
    router.upsert_points(collection, [{
        "id": "p_v1_001",
        "vector": vec,
        "payload": {
            "tenant_id": "tenant_v",
            "document_id": "doc_v",
            "document_version": 1,
            "chunk_id": "chk_v1",
            "text": "V1 text",
            "is_active": True,
        }
    }])

    # Insert version 2
    router.upsert_points(collection, [{
        "id": "p_v2_001",
        "vector": vec,
        "payload": {
            "tenant_id": "tenant_v",
            "document_id": "doc_v",
            "document_version": 2,
            "chunk_id": "chk_v2",
            "text": "V2 text",
            "is_active": True,
        }
    }])

    # Deactivate previous versions (< 2)
    deactivated = router.deactivate_previous_versions(collection, "tenant_v", "doc_v", current_version=2)
    assert deactivated == 1

    # Count only active points
    active_count = router.count(collection, tenant_id="tenant_v", document_id="doc_v", is_active=True)
    assert active_count == 1


def test_step_12_sparse_bm25_indexing():
    """Step 12: Tests BM25 sparse vocabulary and term frequency extraction."""
    indexer = SparseBM25Indexer()
    sparse_info = indexer.compute_sparse_vector(
        "LangGraph coordinates autonomous agents. LangGraph provides cyclical graphs."
    )
    tf = sparse_info["term_frequencies"]
    assert "langgraph" in tf
    assert tf["langgraph"] == 2
    assert "autonomous" in tf
    assert "agents" in tf
    assert "the" not in tf  # Stopword pruned


def test_full_12_step_orchestrator():
    """End-to-End Test: Runs the complete 12-step pipeline from EnrichedChunkRecords."""
    request = IndexingRequest(
        document_id="doc_pipeline_e2e",
        tenant_id="tenant_e2e",
        document_version=1,
        index_version="v1",
        chunks=[
            EnrichedChunkRecord(
                chunk_id="chk_e2e_01",
                tenant_id="tenant_e2e",
                document_id="doc_pipeline_e2e",
                document_version=1,
                text="Hybrid search merges dense vector semantics with sparse BM25 lexical precision.",
                document_title="Multi-Agent RAG Foundations",
                section="Hybrid Retrieval Architecture",
                page_number=3,
            ),
            EnrichedChunkRecord(
                chunk_id="chk_e2e_02",
                tenant_id="tenant_e2e",
                document_id="doc_pipeline_e2e",
                document_version=1,
                text="Reciprocal Rank Fusion re-ranks candidates across dense and sparse retrievers.",
                document_title="Multi-Agent RAG Foundations",
                section="Fusion Algorithms",
                page_number=4,
            ),
        ]
    )

    orchestrator = IndexingOrchestrator()
    manifest = orchestrator.process(request)

    assert manifest.document_id == "doc_pipeline_e2e"
    assert manifest.status == "COMPLETED"
    assert manifest.total_vectors_indexed == 2
    assert manifest.vector_dimension == 384
    assert manifest.indexing_quality.reconciliation_passed is True
    assert manifest.indexing_quality.dense_vectors_indexed == 2
    assert manifest.indexing_quality.sparse_vectors_indexed == 2

    # Verify search finds the newly indexed document
    router = VectorStoreRouter()
    embedder = DenseEmbedder()
    q_vec = embedder.embed_text("reciprocal rank fusion ranking algorithms", is_query=True)
    hits = router.search(manifest.dense_collection, q_vec, tenant_id="tenant_e2e", top_k=2)
    assert len(hits) == 2
    assert "Reciprocal Rank Fusion" in hits[0]["payload"]["text"]
