"""FastAPI application entrypoint for Agent 02 Document Cleaning & Enrichment."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agents.agent_02_document_cleaning_enrichment.app.api.routes import api_router
from agents.agent_02_document_cleaning_enrichment.app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="Agent 02: Document Cleaning & Enrichment Microservice",
    version="2.0.0",
    description="Automated text normalization, boilerplate elimination, NER, entity resolution, and metadata enrichment.",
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
        "version": "2.0.0",
        "endpoints": {
            "health": "/api/v1/health/live",
            "cleaning": "/api/v1/cleaning",
            "enrichment": "/api/v1/enrichment",
        },
    }

