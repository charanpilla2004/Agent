"""Public integration interface for Agent 03 Intelligent Chunking."""
from typing import Optional
from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import (
    CleanedEnrichedDocument,
)
from agents.agent_03_intelligent_chunking.app.schemas.output_schema import (
    ChunkRegistryManifest,
    ChunkingHandoffPayload,
)
from agents.agent_03_intelligent_chunking.app.services.chunking_service import (
    ChunkingService,
)


class Agent03Interface:
    """Entry point interface for pipeline orchestrators invoking Agent 03."""

    @classmethod
    def process_enriched_document(
        cls, enriched_doc: CleanedEnrichedDocument
    ) -> ChunkRegistryManifest:
        """Processes an Agent 02 CleanedEnrichedDocument through the 9-stage chunking pipeline."""
        service = ChunkingService()
        return service.process_enriched_document(enriched_doc)

    @classmethod
    def get_chunk_manifest(
        cls, document_id: str, tenant_id: str = "default_tenant"
    ) -> Optional[ChunkRegistryManifest]:
        """Retrieves an existing ChunkRegistryManifest."""
        service = ChunkingService()
        return service.get_chunk_manifest(document_id, tenant_id=tenant_id)

    @classmethod
    def build_agent_04_handoff(
        cls, manifest: ChunkRegistryManifest
    ) -> ChunkingHandoffPayload:
        """Builds downstream contract for Agent 04 Embedding & Indexing."""
        service = ChunkingService()
        return service.build_agent_04_handoff(manifest)

