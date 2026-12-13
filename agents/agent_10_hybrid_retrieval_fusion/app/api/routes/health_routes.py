"""Liveness, Readiness, Config & Prometheus Metrics Routes for Agent 10."""
from fastapi import APIRouter, Response

from agents.agent_10_hybrid_retrieval_fusion.app.config.settings import settings
from agents.agent_10_hybrid_retrieval_fusion.app.monitoring.metrics import metrics_recorder

router = APIRouter(prefix="/agent-10", tags=["Agent 10: Health & Config"])


@router.get("/health", summary="Liveness check for Agent 10")
async def health_check() -> dict:
    return {
        "status": "healthy",
        "agent": settings.AGENT_NAME,
        "service": settings.SERVICE_NAME,
        "version": settings.AGENT_VERSION,
        "enabled": settings.AGENT_10_ENABLED,
    }


@router.get("/ready", summary="Readiness check for Agent 10 Hybrid Fusion")
async def readiness_check() -> dict:
    return {
        "ready": bool(settings.AGENT_10_ENABLED),
        "algorithm": settings.FUSION_ALGORITHM,
        "rrf_k": settings.RRF_K,
        "configuration_version": settings.CONFIGURATION_VERSION,
        "metrics": metrics_recorder.snapshot(),
    }


@router.get("/config", summary="Active Fusion Runtime Snapshot Configuration")
async def active_config() -> dict:
    return {
        "algorithm": settings.FUSION_ALGORITHM,
        "configuration_version": settings.CONFIGURATION_VERSION,
        "rrf_k": settings.RRF_K,
        "weights": {"dense": settings.WEIGHT_DENSE, "sparse": settings.WEIGHT_SPARSE},
        "limits": {
            "max_dense_results": settings.MAX_DENSE_RESULTS,
            "max_sparse_results": settings.MAX_SPARSE_RESULTS,
            "max_candidates": settings.MAX_CANDIDATES,
            "top_n": settings.DEFAULT_TOP_N,
        },
        "multi_query": {
            "enabled": settings.MULTI_QUERY_ENABLED,
            "aggregation": settings.MULTI_QUERY_AGGREGATION,
            "normalize_by_query_count": settings.NORMALIZE_BY_QUERY_COUNT,
        },
        "subquestion_coverage": {
            "enabled": settings.SUBQUESTION_COVERAGE_ENABLED,
            "min_candidates_per_subquestion": settings.MIN_CANDIDATES_PER_SUBQUESTION,
        },
        "failure_handling": {
            "allow_partial_results": settings.ALLOW_PARTIAL_RESULTS,
            "fail_if_both_retrievers_fail": settings.FAIL_IF_BOTH_RETRIEVERS_FAIL,
            "reject_malformed_records": settings.REJECT_MALFORMED_RECORDS,
        },
    }


@router.get("/metrics", summary="Prometheus Metrics for Agent 10")
async def prometheus_metrics() -> Response:
    return Response(
        content=metrics_recorder.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
