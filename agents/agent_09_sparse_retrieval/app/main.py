"""Standalone FastAPI Entrypoint for Agent 9: Sparse Retrieval Agent."""
from fastapi import FastAPI

from agents.agent_09_sparse_retrieval.app.api.routes.sparse_routes import router as sparse_router
from agents.agent_09_sparse_retrieval.app.core.config import settings


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agent 9 — Sparse Retrieval Agent",
        version=settings.AGENT_VERSION,
        description="Production Multi-Tenant Lexical BM25, Phrase, Proximity & Exact Identifier Retrieval Agent",
    )
    # Expose both prompt-specified root routes and /api/v1/agents/agent-09 convention routes
    app.include_router(sparse_router)
    app.include_router(sparse_router, prefix="/api/v1/agents/agent-09")
    return app


app = create_app()
