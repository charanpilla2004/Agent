"""FastAPI application entrypoint for Agent 04 Vector Indexing & Hybrid Search."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agents.agent_04_indexing_embedding.app.api.routes import api_router
from agents.agent_04_indexing_embedding.app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="Agent 04: Vector Indexing & Hybrid Search Microservice",
    version="1.0.0",
    description="Dense vector embedding generation, sparse BM25 indexing, and hybrid vector store routing.",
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
        "status": settings.status,
        "version": "1.0.0",
        "endpoints": {
            "health": "/api/v1/health/live",
            "indexing": "/api/v1/indexing",
            "document_index": "/api/v1/indexing/document/{document_id}",
        },
    }
