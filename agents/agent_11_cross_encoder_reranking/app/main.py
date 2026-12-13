"""Standalone FastAPI Entrypoint for Agent 11: Cross-Encoder Reranking Agent."""
from fastapi import FastAPI

from agents.agent_11_cross_encoder_reranking.app.api.health import router as health_router
from agents.agent_11_cross_encoder_reranking.app.api.routes import router as rerank_router
from agents.agent_11_cross_encoder_reranking.app.config.settings import settings


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agent 11 — Cross-Encoder Reranking Agent",
        version=settings.AGENT_VERSION,
        description="Production Multi-Tenant PyTorch Cross-Encoder Reranking Microservice",
    )
    app.include_router(health_router)
    app.include_router(rerank_router)
    app.include_router(health_router, prefix="/api/v1")
    app.include_router(rerank_router, prefix="/api/v1")
    return app


app = create_app()
