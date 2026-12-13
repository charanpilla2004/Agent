"""Standalone FastAPI Entrypoint for Agent 12 — Evidence Evaluation & Adaptive Retrieval."""
from fastapi import FastAPI

from agents.agent_12_evidence_evaluation_adaptive.app.api.health import router as health_router
from agents.agent_12_evidence_evaluation_adaptive.app.api.routes import router as evaluation_router
from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.SERVICE_NAME,
        version=settings.SCHEMA_VERSION,
        description="Production Multi-Tenant Evidence Evaluation, CRAG, Self-RAG & Bounded Adaptive Retrieval Agent",
    )
    application.include_router(health_router)
    application.include_router(evaluation_router)
    return application


app = create_app()
