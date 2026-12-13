"""Standalone FastAPI Entrypoint for Agent 10: Hybrid Retrieval & Fusion Agent."""
from fastapi import FastAPI

from agents.agent_10_hybrid_retrieval_fusion.app.api.routes.fusion_routes import router as fusion_router
from agents.agent_10_hybrid_retrieval_fusion.app.api.routes.health_routes import router as health_router
from agents.agent_10_hybrid_retrieval_fusion.app.config.settings import settings


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agent 10 — Hybrid Retrieval and Fusion Agent",
        version=settings.AGENT_VERSION,
        description="Production Multi-Tenant RRF, Weighted RRF & Multi-Query RAG-Fusion Service",
    )
    app.include_router(health_router)
    app.include_router(fusion_router)
    app.include_router(health_router, prefix="/api/v1")
    app.include_router(fusion_router, prefix="/api/v1")
    return app


app = create_app()
