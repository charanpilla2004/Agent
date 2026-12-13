"""Standalone FastAPI Entrypoint for Agent 14 — Grounded Answer Generation Agent."""
from fastapi import FastAPI

from agents.agent_14_grounded_answer_generation.app.api.routes import router as agent14_router
from agents.agent_14_grounded_answer_generation.app.config import settings


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.SERVICE_NAME,
        version=settings.AGENT_VERSION,
        description="Production Multi-Provider Grounded Answer Generation Agent consuming Agent 13 Context Packages",
    )
    application.include_router(agent14_router)
    return application


app = create_app()
