"""Standalone FastAPI Entrypoint for Agent 13 — Context Engineering & Assembly."""
from fastapi import FastAPI

from agents.agent_13_context_engineering_assembly.app.api.health import router as health_router
from agents.agent_13_context_engineering_assembly.app.api.routes import router as context_router
from agents.agent_13_context_engineering_assembly.app.config.settings import settings


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.SERVICE_NAME,
        version=settings.SCHEMA_VERSION,
        description="Production Multi-Tenant Context Engineering, Budgeting, Compression & Citation Assembly Agent",
    )
    application.include_router(health_router)
    application.include_router(context_router)
    return application


app = create_app()
