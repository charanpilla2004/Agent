from fastapi import APIRouter
from agents.agent_02_document_cleaning_enrichment.app.api.routes.cleaning_routes import router as cleaning_router
from agents.agent_02_document_cleaning_enrichment.app.api.routes.enrichment_routes import router as enrichment_router
from agents.agent_02_document_cleaning_enrichment.app.api.routes.health_routes import router as health_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(cleaning_router)
api_router.include_router(enrichment_router)

__all__ = ["api_router", "cleaning_router", "enrichment_router", "health_router"]

