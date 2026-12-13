"""API endpoints for document understanding, NER, classification, and enrichment."""
from fastapi import APIRouter, HTTPException, status
from agents.agent_02_document_cleaning_enrichment.app.repositories.document_repository import (
    DocumentRepository,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.document_schema import (
    Agent01IngestionInput,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import (
    CleanedEnrichedDocument,
)
from agents.agent_02_document_cleaning_enrichment.app.services.enrichment_orchestrator import (
    EnrichmentOrchestrator,
)

router = APIRouter(prefix="/enrichment", tags=["Document Understanding & Enrichment"])


@router.post("", response_model=CleanedEnrichedDocument, summary="Enrich Document from Agent 01 Ingestion")
async def enrich_document(input_data: Agent01IngestionInput):
    """Executes the full Document Cleaning & Enrichment pipeline."""
    try:
        orchestrator = EnrichmentOrchestrator()
        result = orchestrator.process(input_data)
        DocumentRepository().save(result)
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Enrichment pipeline failed: {str(e)}",
        )


@router.get("/document/{document_id}", response_model=CleanedEnrichedDocument, summary="Fetch Enriched Document Contract")
async def get_enriched_document(document_id: str, tenant_id: str = "default_tenant"):
    """Retrieves an existing enriched document by document_id and tenant_id."""
    doc = DocumentRepository().get_by_id(document_id, tenant_id=tenant_id)
    if not doc:
        # Fallback: search across all tenant folders in storage_data/enriched
        base_dir = Path("storage_data/enriched")
        if base_dir.exists():
            matches = list(base_dir.glob(f"*/{document_id}_enriched.json"))
            if matches:
                content = matches[0].read_text(encoding="utf-8")
                return CleanedEnrichedDocument.model_validate_json(content)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Enriched document '{document_id}' not found for tenant '{tenant_id}'.",
        )
    return doc

