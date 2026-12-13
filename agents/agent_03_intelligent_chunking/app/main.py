"""FastAPI application entrypoint for Agent 03 Intelligent Chunking & Chunk Management."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agents.agent_03_intelligent_chunking.app.api.routes import api_router
from agents.agent_03_intelligent_chunking.app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="Agent 03: Intelligent Chunking & Chunk Registry Microservice",
    version="1.0.0",
    description="Multi-strategy chunking, parent-child hierarchies, semantic boundary preservation, and dual-write storage registry.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "service": settings.service_name,
        "status": "online",
        "version": "1.0.0",
        "endpoints": {
            "health": "/api/v1/health/live",
            "chunking": "/api/v1/chunking",
            "document_chunks": "/api/v1/chunking/document/{document_id}",
            "handoff": "/api/v1/chunking/document/{document_id}/handoff",
        },
    }
