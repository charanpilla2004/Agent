"""Standalone FastAPI Application Entrypoint for Agent 7."""
from fastapi import FastAPI

from agents.agent_07_query_transformation_decomposition.app.api.routes.health import (
    router as health_router,
)
from agents.agent_07_query_transformation_decomposition.app.api.routes.transformation import (
    router as transformation_router,
)
from agents.agent_07_query_transformation_decomposition.app.core.config import settings

app = FastAPI(
    title="Agent 7 — Query Transformation and Decomposition Agent",
    version=settings.AGENT_VERSION,
)
app.include_router(transformation_router, prefix="/api/v1")
app.include_router(health_router, prefix="/api/v1")
