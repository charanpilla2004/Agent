"""Standalone FastAPI Entrypoint for Agent 8: Dense Retrieval Agent."""
from fastapi import FastAPI

from agents.agent_08_dense_retrieval.app.api.routes.health import router as health_router
from agents.agent_08_dense_retrieval.app.api.routes.retrieval import router as retrieval_router
from agents.agent_08_dense_retrieval.app.core.config import settings


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agent 8 — Dense Retrieval Agent",
        version=settings.AGENT_VERSION,
        description="Production Multi-Tenant Dense Vector Retrieval Agent",
    )
    app.include_router(health_router, prefix="/api/v1")
    app.include_router(retrieval_router, prefix="/api/v1")
    return app


app = create_app()
