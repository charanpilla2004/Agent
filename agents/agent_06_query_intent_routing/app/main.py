"""Standalone FastAPI Entrypoint for Agent 06 Microservice Deployment."""
from fastapi import FastAPI

from agents.agent_06_query_intent_routing.app.api.routes import router as agent6_router
from agents.agent_06_query_intent_routing.app.config.settings import settings

app = FastAPI(
    title="Agent 06 — Query Intent Classification, Routing, Decomposition & RAG-Fusion Agent",
    version=settings.AGENT_VERSION,
)
app.include_router(agent6_router, prefix="/api/v1")
