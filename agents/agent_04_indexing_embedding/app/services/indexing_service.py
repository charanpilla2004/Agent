"""Service layer facade for Agent 04 Vector Indexing & Hybrid Search."""
from typing import Any, Dict, List, Optional, Union

from agents.agent_03_intelligent_chunking.app.schemas.output_schema import ChunkRegistryManifest
from agents.agent_04_indexing_embedding.app.core.dense_embedder import DenseEmbedder
from agents.agent_04_indexing_embedding.app.core.vector_router import VectorStoreRouter
from agents.agent_04_indexing_embedding.app.repositories.index_repository import IndexRepository
from agents.agent_04_indexing_embedding.app.repositories.job_repository import JobRepository
from agents.agent_04_indexing_embedding.app.schemas.input_schema import IndexingRequest
from agents.agent_04_indexing_embedding.app.schemas.job_schema import IndexingJobRecord
from agents.agent_04_indexing_embedding.app.schemas.output_schema import VectorIndexManifest
from agents.agent_04_indexing_embedding.app.services.indexing_orchestrator import IndexingOrchestrator


class IndexingService:
    """High-level facade providing indexing, job tracking, and vector search operations."""

    def __init__(self):
        self.orchestrator = IndexingOrchestrator()
        self.repository = IndexRepository()
        self.job_repo = JobRepository()
        self.router = VectorStoreRouter()
        self.embedder = DenseEmbedder()

    def process_chunks(self, manifest: ChunkRegistryManifest) -> VectorIndexManifest:
        """Processes chunks from Agent 03 ChunkRegistryManifest into dense and sparse stores."""
        return self.orchestrator.process(manifest)

    def process_request(self, request: IndexingRequest) -> VectorIndexManifest:
        """Processes an explicit IndexingRequest containing chunk records."""
        return self.orchestrator.process(request)

    def get_index_manifest(self, document_id: str, tenant_id: str = "default_tenant") -> Optional[VectorIndexManifest]:
        """Loads index manifest from disk."""
        return self.repository.get_by_id(document_id, tenant_id=tenant_id)

    def get_job(self, job_id: str) -> Optional[IndexingJobRecord]:
        """Fetches indexing job record by job_id."""
        return self.job_repo.get_job(job_id)

    def list_jobs(self, tenant_id: Optional[str] = None, limit: int = 50) -> List[IndexingJobRecord]:
        """Lists recent indexing jobs."""
        return self.job_repo.list_jobs(tenant_id=tenant_id, limit=limit)

    def search_vectors(
        self,
        query: str,
        tenant_id: str = "default_tenant",
        top_k: int = 5,
        collection_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Encodes query with asymmetric query instruction and searches vector collection."""
        coll = collection_name or self.orchestrator.collection_name
        query_vec = self.embedder.embed_text(query, is_query=True)
        return self.router.search(
            collection_name=coll,
            query_vector=query_vec,
            tenant_id=tenant_id,
            top_k=top_k,
        )
