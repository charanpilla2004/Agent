"""API routes package."""
from multi_agent_rag.services.agent_01_document_ingestion.app.api.chat_routes import (
    router as chat_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.api.document_routes import (
    router as document_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.api.health_routes import (
    router as health_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.api.processing_routes import (
    router as processing_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.api.ui_routes import (
    router as ui_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.api.upload_routes import (
    router as upload_router,
)

__all__ = [
    "upload_router",
    "document_router",
    "processing_router",
    "health_router",
    "ui_router",
    "chat_router",
]
