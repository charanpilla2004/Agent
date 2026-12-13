"""API endpoints for Agent 03 Intelligent Chunking & Chunk Management."""
from fastapi import APIRouter, HTTPException, status
from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import (
    CleanedEnrichedDocument,
)
from agents.agent_03_intelligent_chunking.app.repositories.chunk_repository import (
    ChunkRepository,
)
from agents.agent_03_intelligent_chunking.app.schemas.output_schema import (
    ChunkRegistryManifest,
    ChunkingHandoffPayload,
)
from agents.agent_03_intelligent_chunking.app.services.chunking_orchestrator import (
    ChunkingOrchestrator,
)
from agents.agent_03_intelligent_chunking.app.services.chunking_service import (
    ChunkingService,
)

router = APIRouter(prefix="/chunking", tags=["Intelligent Chunking & Chunk Registry"])


@router.post("", response_model=ChunkRegistryManifest, summary="Chunk Document from Agent 02 Output")
async def chunk_enriched_document(enriched_doc: CleanedEnrichedDocument):
    """Executes the full 9-step Agent 03 Intelligent Chunking pipeline on a CleanedEnrichedDocument."""
    try:
        service = ChunkingService()
        manifest = service.process_enriched_document(enriched_doc)
        return manifest
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chunking pipeline failed: {str(e)}",
        )


@router.get("/document/{document_id}", response_model=ChunkRegistryManifest, summary="Fetch Chunk Registry Manifest")
async def get_chunk_manifest(document_id: str, tenant_id: str = "default_tenant"):
    """Retrieves an existing ChunkRegistryManifest by document_id and tenant_id."""
    repo = ChunkRepository()
    manifest = repo.get_by_id(document_id, tenant_id=tenant_id)
    if manifest:
        return manifest

    # Fallback 1: Auto-generate chunks if enriched document exists
    try:
        from pathlib import Path
        from agents.agent_02_document_cleaning_enrichment.app.repositories.document_repository import (
            DocumentRepository as EnrichedRepo,
        )
        from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import (
            CleanedEnrichedDocument,
        )

        enr_doc = EnrichedRepo().get_by_id(document_id, tenant_id=tenant_id)
        if not enr_doc:
            base_dir = Path("storage_data/enriched")
            if base_dir.exists():
                matches = list(base_dir.glob(f"*/{document_id}_enriched.json"))
                if matches:
                    content = matches[0].read_text(encoding="utf-8")
                    enr_doc = CleanedEnrichedDocument.model_validate_json(content)

        if enr_doc:
            orch = ChunkingOrchestrator()
            manifest = orch.process(enr_doc)
            repo.save(manifest)
            return manifest
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning("On-the-fly chunking fallback failed: %s", e)

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Chunk registry manifest for document '{document_id}' not found.",
    )


@router.get("/document/{document_id}/handoff", response_model=ChunkingHandoffPayload, summary="Fetch Agent 04 Handoff Contract")
async def get_agent_04_handoff(document_id: str, tenant_id: str = "default_tenant"):
    """Builds and returns the downstream handoff contract for Agent 04 Embedding & Indexing."""
    manifest = ChunkRepository().get_by_id(document_id, tenant_id=tenant_id)
    if not manifest:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Cannot build Agent 04 handoff: chunks for document '{document_id}' not found.",
        )
    service = ChunkingService()
    return service.build_agent_04_handoff(manifest)

