"""API endpoints for Agent 04 Vector Indexing & Hybrid Search."""
from typing import Any, Dict, List, Optional, Union
from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from agents.agent_03_intelligent_chunking.app.schemas.output_schema import ChunkRegistryManifest
from agents.agent_04_indexing_embedding.app.schemas.input_schema import IndexingRequest
from agents.agent_04_indexing_embedding.app.schemas.job_schema import IndexingJobRecord
from agents.agent_04_indexing_embedding.app.schemas.output_schema import VectorIndexManifest
from agents.agent_04_indexing_embedding.app.services.indexing_service import IndexingService

router = APIRouter(prefix="/indexing", tags=["Vector Indexing & Hybrid Search"])


class VectorSearchRequest(BaseModel):
    query: str = Field(..., description="Semantic search query text")
    tenant_id: str = Field(default="default_tenant", description="Tenant isolation key")
    top_k: int = Field(default=5, description="Number of top nearest neighbors to retrieve")
    collection_name: Optional[str] = Field(default=None, description="Optional target collection")


@router.post("", response_model=VectorIndexManifest, summary="Index Document Chunks from Agent 03")
async def index_document_chunks(payload: Union[ChunkRegistryManifest, IndexingRequest, Dict[str, Any]]):
    """Generates dense embeddings and sparse BM25 index for chunks."""
    try:
        service = IndexingService()
        if isinstance(payload, ChunkRegistryManifest):
            result = service.process_chunks(payload)
        elif isinstance(payload, IndexingRequest):
            result = service.process_request(payload)
        else:
            result = service.orchestrator.process(payload)
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vector indexing pipeline failed: {str(e)}",
        )


@router.get("/document/{document_id}", response_model=VectorIndexManifest, summary="Fetch Vector Index Manifest")
async def get_index_manifest(document_id: str, tenant_id: str = "default_tenant"):
    """Retrieves an existing VectorIndexManifest by document_id and tenant_id."""
    service = IndexingService()
    manifest = service.get_index_manifest(document_id, tenant_id=tenant_id)
    if not manifest:
        # Fallback: Check if document has chunks in Agent 03 repository or database and auto-index on demand
        try:
            from agents.agent_03_intelligent_chunking.interface import Agent03Interface
            chunk_manifest = Agent03Interface.get_chunk_manifest(document_id, tenant_id=tenant_id)
            if chunk_manifest and (chunk_manifest.child_chunks or chunk_manifest.chunks):
                manifest = service.process_chunks(chunk_manifest)
                return manifest
        except Exception:
            pass

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Vector index manifest for document '{document_id}' not found.",
        )
    return manifest


@router.get("/jobs/{job_id}", response_model=IndexingJobRecord, summary="Get Indexing Job Status")
async def get_job_status(job_id: str):
    """Fetches real-time status and chunk progress for an indexing job."""
    service = IndexingService()
    job = service.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Indexing job '{job_id}' not found.",
        )
    return job


@router.get("/jobs", response_model=List[IndexingJobRecord], summary="List Recent Indexing Jobs")
async def list_indexing_jobs(tenant_id: Optional[str] = None, limit: int = Query(default=20, ge=1, le=100)):
    """Lists recent indexing jobs."""
    service = IndexingService()
    return service.list_jobs(tenant_id=tenant_id, limit=limit)


@router.post("/search", summary="Search Indexed Vectors")
async def search_vectors(request: VectorSearchRequest):
    """Executes semantic nearest-neighbor search against active indexed chunks."""
    try:
        service = IndexingService()
        hits = service.search_vectors(
            query=request.query,
            tenant_id=request.tenant_id,
            top_k=request.top_k,
            collection_name=request.collection_name,
        )
        return {
            "query": request.query,
            "tenant_id": request.tenant_id,
            "total_hits": len(hits),
            "hits": hits,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vector search failed: {str(e)}",
        )
