from fastapi import APIRouter
from agents.agent_03_intelligent_chunking.app.api.routes.chunking_routes import router as chunking_router
from agents.agent_03_intelligent_chunking.app.api.routes.health_routes import router as health_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(chunking_router)

__all__ = ["api_router", "chunking_router", "health_router"]
