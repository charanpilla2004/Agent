"""Unit tests for Agent 04 Vector Indexing & Hybrid Search."""
import asyncio
import pytest
from agents.agent_04_indexing_embedding.interface import Agent04Interface
from agents.agent_04_indexing_embedding.app.services.indexing_service import IndexingService
from agents.agent_03_intelligent_chunking.app.schemas.output_schema import ChunkRegistryManifest
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import Chunk, ChunkMetadata


def test_agent_04_interface_status():
    """Verifies that Agent 04 reports its active microservice contract."""
    payload = {
        "document_id": "doc_test_123",
        "tenant_id": "default_tenant",
        "chunks": [
            {
                "chunk_id": "chk_001",
                "text": "LangGraph manages stateful multi-agent workflows.",
                "embedding_text": "Document: Multi-Agent Architecture\nSection: Workflow\n\nLangGraph manages stateful multi-agent workflows.",
                "document_title": "Multi-Agent Architecture",
                "page_number": 1,
            }
        ],
    }
    res = asyncio.run(Agent04Interface.index_chunks(payload))
    assert res["status"] == "active"
    assert res["retrieval_ready"] is True
    assert "Successfully indexed" in res["message"]


def test_indexing_orchestrator_pipeline():
    """Verifies that Agent 04 indexing orchestrator produces a valid VectorIndexManifest."""
    dummy_manifest = ChunkRegistryManifest(
        document_id="doc_test_456",
        tenant_id="default_tenant",
        status="COMPLETED",
        total_chunks=1,
        chunks=[
            Chunk(
                chunk_id="chk_456_001",
                document_id="doc_test_456",
                tenant_id="default_tenant",
                chunk_index=0,
                content="Vector search enables high precision semantic retrieval over enterprise knowledge bases.",
                contextualized_content="Document: Vector DBs\n\nVector search enables high precision semantic retrieval over enterprise knowledge bases.",
                metadata=ChunkMetadata(
                    document_id="doc_test_456",
                    strategy="recursive",
                    token_count=15,
                    char_count=85,
                    content_hash="hash_456_001",
                    page_number=1,
                ),
            )
        ],
    )
    service = IndexingService()
    result = service.process_chunks(dummy_manifest)
    assert result.document_id == "doc_test_456"
    assert result.vector_dimension == 384
    assert result.status == "COMPLETED"
    assert result.total_vectors_indexed == 1
    assert result.indexing_quality.dense_vectors_indexed == 1
    assert result.indexing_quality.reconciliation_passed is True


def test_semantic_vector_search():
    """Verifies that indexed vectors can be queried via nearest-neighbor similarity search."""
    hits = Agent04Interface.search_vectors(
        query="semantic retrieval vector search",
        tenant_id="default_tenant",
        top_k=3,
    )
    assert len(hits) > 0
    top_hit = hits[0]
    assert "score" in top_hit
    assert top_hit["score"] > 0.0
    assert "payload" in top_hit
    assert "text" in top_hit["payload"]
