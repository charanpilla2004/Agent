from fastapi import APIRouter
from agents.agent_04_indexing_embedding.app.api.routes.health_routes import router as health_router
from agents.agent_04_indexing_embedding.app.api.routes.indexing_routes import router as indexing_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(indexing_router)

__all__ = ["api_router", "health_router", "indexing_router"]
