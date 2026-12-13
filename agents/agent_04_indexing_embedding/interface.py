"""Agent 04: Vector Indexing & Hybrid Search Interface.
Consumes ChunkRegistryManifest from Agent 03 and generates dense embeddings and BM25 sparse indexes.
Status: ACTIVE 🟢
"""
from typing import Any, Dict, List, Optional, Union
from agents.agent_03_intelligent_chunking.app.schemas.output_schema import ChunkRegistryManifest
from agents.agent_04_indexing_embedding.app.schemas.input_schema import IndexingRequest
from agents.agent_04_indexing_embedding.app.schemas.output_schema import VectorIndexManifest
from agents.agent_04_indexing_embedding.app.services.indexing_service import IndexingService


class Agent04Interface:
    """Consumes Agent 03 ChunkRegistryManifest and generates dense vector embeddings and BM25 indexes."""

    @staticmethod
    async def index_chunks(chunks_payload: dict[str, Any]) -> dict[str, Any]:
        """Indexes semantically enriched chunks into ChromaDB vector store."""
        service = IndexingService()
        manifest = service.orchestrator.process(chunks_payload)
        return {
            "status": "active",
            "message": f"Successfully indexed {manifest.total_vectors_indexed} chunks.",
            "retrieval_ready": True,
            "manifest": manifest.model_dump(mode="json"),
        }

    @classmethod
    def process_chunks(cls, manifest: ChunkRegistryManifest) -> VectorIndexManifest:
        """Processes chunks through the full 12-step indexing pipeline."""
        service = IndexingService()
        return service.process_chunks(manifest)

    @classmethod
    def process_request(cls, request: IndexingRequest) -> VectorIndexManifest:
        """Processes explicit IndexingRequest containing chunk records."""
        service = IndexingService()
        return service.process_request(request)

    @classmethod
    def get_index_manifest(cls, document_id: str, tenant_id: str = "default_tenant") -> Optional[VectorIndexManifest]:
        """Fetches index manifest for a document."""
        service = IndexingService()
        return service.get_index_manifest(document_id, tenant_id=tenant_id)

    @classmethod
    def search_vectors(
        cls,
        query: str,
        tenant_id: str = "default_tenant",
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Performs nearest-neighbor similarity search against indexed vector collection."""
        service = IndexingService()
        return service.search_vectors(query, tenant_id=tenant_id, top_k=top_k)
