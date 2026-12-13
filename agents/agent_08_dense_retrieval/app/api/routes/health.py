"""Liveness, Readiness & Prometheus Telemetry Routes for Agent 8."""
from fastapi import APIRouter, Response

from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.integrations.embedding_provider import Agent8EmbeddingProvider
from agents.agent_08_dense_retrieval.app.integrations.vector_store_client import VectorStoreClient
from agents.agent_08_dense_retrieval.app.monitoring.metrics import metrics_recorder

router = APIRouter(prefix="/agents/agent-08", tags=["Agent 08: Health & Readiness"])

_vector_client = VectorStoreClient()
_emb_provider = Agent8EmbeddingProvider()


@router.get("/health", summary="Liveness check for Agent 8")
async def health_check() -> dict:
    return {
        "status": "healthy",
        "agent": settings.AGENT_NAME,
        "service": settings.SERVICE_NAME,
        "version": settings.AGENT_VERSION,
        "vector_backend": settings.VECTOR_DB_PROVIDER,
    }


@router.get("/ready", summary="Readiness check verifying vector store, collection & embedding service")
async def readiness_check() -> dict:
    vec_ok = _vector_client.check_health()
    col_info = _vector_client.inspect_collection(settings.COLLECTION_NAME) if vec_ok else None
    emb_ok = _emb_provider.get_embedder(settings.EMBEDDING_MODEL, settings.EMBEDDING_DIMENSIONS) is not None
    ready = bool(vec_ok and col_info and col_info.exists and emb_ok)
    return {
        "ready": ready,
        "vector_store_connected": vec_ok,
        "collection_name": settings.COLLECTION_NAME,
        "collection_exists": bool(col_info and col_info.exists),
        "collection_records": col_info.record_count if col_info else 0,
        "embedding_service_ready": emb_ok,
        "metrics": metrics_recorder.snapshot(),
    }


@router.get("/metrics", summary="Prometheus metrics endpoint for Agent 8")
async def prometheus_metrics() -> Response:
    return Response(
        content=metrics_recorder.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
