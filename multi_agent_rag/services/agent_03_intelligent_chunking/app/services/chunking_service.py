"""Service layer facade for Agent 03 Intelligent Chunking & Chunk Management."""
from typing import Optional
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


class ChunkingService:
    """Service facade coordinating document chunking, registry, and retrieval."""

    def __init__(self, orchestrator: Optional[ChunkingOrchestrator] = None):
        self.orchestrator = orchestrator or ChunkingOrchestrator()
        self.repository = ChunkRepository()

    def process_enriched_document(
        self, enriched_doc: CleanedEnrichedDocument
    ) -> ChunkRegistryManifest:
        """Executes the full 9-step chunking pipeline on an enriched document."""
        return self.orchestrator.process(enriched_doc)

    def get_chunk_manifest(
        self, document_id: str, tenant_id: str = "default_tenant"
    ) -> Optional[ChunkRegistryManifest]:
        """Retrieves an existing chunk manifest by document ID."""
        return self.repository.get_by_id(document_id, tenant_id=tenant_id)

    def build_agent_04_handoff(
        self, manifest: ChunkRegistryManifest
    ) -> ChunkingHandoffPayload:
        """Prepares the handoff payload for Agent 04 Embedding & Indexing."""
        import uuid
        return ChunkingHandoffPayload(
            event_id=f"evt_chk_{uuid.uuid4().hex[:12]}",
            event_type="document.chunking.completed",
            source_agent="agent_03_intelligent_chunking",
            target_agent="agent_04_indexing_embedding",
            document_id=manifest.document_id,
            tenant_id=manifest.tenant_id,
            manifest=manifest,
        )
