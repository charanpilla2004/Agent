from fastapi import APIRouter
from agents.agent_01_document_ingestion.app.api.routes.health_routes import router as health_router
from agents.agent_01_document_ingestion.app.api.routes.upload_routes import router as upload_router
from agents.agent_01_document_ingestion.app.api.routes.processing_routes import router as processing_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(upload_router)
api_router.include_router(processing_router)

__all__ = ["api_router", "health_router", "upload_router", "processing_router"]
