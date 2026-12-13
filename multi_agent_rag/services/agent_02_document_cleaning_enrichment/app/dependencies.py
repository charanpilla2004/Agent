"""FastAPI dependency injection providers for Agent 02."""
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.config import (
    Agent02Settings,
    settings,
)
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.repositories.document_repository import (
    DocumentRepository,
)
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.services.enrichment_orchestrator import (
    EnrichmentOrchestrator,
)


def get_settings() -> Agent02Settings:
    return settings


def get_orchestrator() -> EnrichmentOrchestrator:
    return EnrichmentOrchestrator()


def get_repository() -> DocumentRepository:
    return DocumentRepository()

