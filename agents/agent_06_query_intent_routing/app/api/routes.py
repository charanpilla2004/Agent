"""FastAPI routes for Agent 06: Query Intent Classification, Routing, Decomposition & RAG-Fusion."""
import time
from fastapi import APIRouter, Depends, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.orm import Session

from agents.agent_06_query_intent_routing.app.api.dependencies import (
    get_sync_db,
    verify_request_identity_match,
)
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.orchestration.graph import HAS_LANGGRAPH
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    DomainClassification,
    IntentClassification,
    QueryTypeClassification,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import QueryDecompositionResult
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import RAGFusionPlan
from agents.agent_06_query_intent_routing.app.schemas.request import Agent6Request
from agents.agent_06_query_intent_routing.app.schemas.response import Agent6Response
from agents.agent_06_query_intent_routing.app.services.classification_service import ClassificationService
from agents.agent_06_query_intent_routing.app.services.context_builder import ContextBuilderService
from agents.agent_06_query_intent_routing.app.services.decomposition_service import DecompositionService
from agents.agent_06_query_intent_routing.app.services.rag_fusion_service import RAGFusionService
from agents.agent_06_query_intent_routing.app.services.routing_service import RoutingService

router = APIRouter(prefix="/agent-6", tags=["Agent 06: Intent, Routing, Decomposition & RAG-Fusion"])


@router.post("/route", response_model=Agent6Response, summary="Produce full Agent 06 Execution Plan")
async def route_query(
    request: Agent6Request = Depends(verify_request_identity_match),
    db: Session = Depends(get_sync_db),
) -> Agent6Response:
    """Primary orchestrator endpoint returning classification, decomposition, RAG-Fusion, KB/tool & routing plan."""
    service = RoutingService(db_session=db)
    return service.route(request)


@router.post("/classify", summary="Run Modules 1-7 Classification & Requirement Detection")
async def classify_query(
    request: Agent6Request = Depends(verify_request_identity_match),
    db: Session = Depends(get_sync_db),
) -> dict:
    sec_ctx = request.to_authenticated_context()
    history = ContextBuilderService(db_session=db).build_context(request, sec_ctx)
    details = ClassificationService().classify_all(query=request.query, history=history)
    return {
        "request_id": request.request_id,
        "tenant_id": sec_ctx.tenant_id,
        "conversation_signal": details["conversation_signal"].model_dump(mode="json"),
        "intent": details["intent_details"].model_dump(mode="json"),
        "query_type": details["query_type_details"].model_dump(mode="json"),
        "domain": details["domain_details"].model_dump(mode="json"),
        "retrieval_requirement": details["retrieval_requirement_details"].model_dump(mode="json"),
        "database_requirement": details["database_requirement_details"].model_dump(mode="json"),
        "api_requirement": details["api_requirement_details"].model_dump(mode="json"),
        "multi_document_requirement": details["multi_document_details"].model_dump(mode="json"),
    }


@router.post("/decompose", response_model=QueryDecompositionResult, summary="Internal Diagnostic: Query Decomposition")
async def decompose_query(
    request: Agent6Request = Depends(verify_request_identity_match),
    db: Session = Depends(get_sync_db),
) -> QueryDecompositionResult:
    sec_ctx = request.to_authenticated_context()
    history = ContextBuilderService(db_session=db).build_context(request, sec_ctx)
    details = ClassificationService().classify_all(query=request.query, history=history)
    return DecompositionService().decompose(
        request_id=request.request_id,
        query=request.query,
        security_context=sec_ctx,
        intent_res=details["intent_details"],
        domain_res=details["domain_details"],
        db_req=details["database_requirement_details"],
        api_req=details["api_requirement_details"],
        multi_doc_req=details["multi_document_details"],
        conv_signal=details["conversation_signal"],
    )


@router.post("/generate-search-queries", response_model=RAGFusionPlan, summary="Internal Diagnostic: RAG-Fusion Planning")
async def generate_fusion_queries(
    request: Agent6Request = Depends(verify_request_identity_match),
    db: Session = Depends(get_sync_db),
) -> RAGFusionPlan:
    sec_ctx = request.to_authenticated_context()
    history = ContextBuilderService(db_session=db).build_context(request, sec_ctx)
    details = ClassificationService().classify_all(query=request.query, history=history)
    decomp = DecompositionService().decompose(
        request_id=request.request_id,
        query=request.query,
        security_context=sec_ctx,
        intent_res=details["intent_details"],
        domain_res=details["domain_details"],
        db_req=details["database_requirement_details"],
        api_req=details["api_requirement_details"],
        multi_doc_req=details["multi_document_details"],
        conv_signal=details["conversation_signal"],
    )
    return RAGFusionService().build_plan(
        query=request.query,
        security_context=sec_ctx,
        intent_res=details["intent_details"],
        query_type_res=details["query_type_details"],
        domain_res=details["domain_details"],
        retrieval_req=details["retrieval_requirement_details"],
        decomp_res=decomp,
    )


@router.get("/health", summary="Agent 06 Liveness & Configuration Readiness")
async def agent6_health() -> dict:
    return {
        "status": "healthy" if settings.AGENT_6_ENABLED else "disabled",
        "service": settings.SERVICE_NAME,
        "version": settings.AGENT_VERSION,
        "langgraph_native": HAS_LANGGRAPH,
        "decomposition_enabled": settings.QUERY_DECOMPOSITION_ENABLED,
        "rag_fusion_enabled": settings.RAG_FUSION_ENABLED,
        "rrf_k": settings.RAG_FUSION_RRF_K,
        "timestamp": time.time(),
    }


@router.get("/metrics", summary="Prometheus Metrics for Agent 06")
async def agent6_metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
