"""Standalone FastAPI microservice entrypoint for Agent 05: Query Intake and Validation."""
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from database.connection import sync_engine
from database.models import Base
from agents.agent_05_query_intake_validation.app.api.chat_routes import router as chat_router
from agents.agent_05_query_intake_validation.app.api.health_routes import router as health_router
from agents.agent_05_query_intake_validation.app.core.config import settings
from agents.agent_05_query_intake_validation.app.core.exceptions import Agent05Error
from agents.agent_05_query_intake_validation.app.core.logging import logger
from agents.agent_05_query_intake_validation.app.middleware.request_context import (
    RequestContextMiddleware,
)
from agents.agent_05_query_intake_validation.app.schemas.error_response import (
    ErrorDetail,
    ErrorResponse,
)
from agents.agent_05_query_intake_validation.app.services.request_id_service import (
    RequestIdService,
)


def register_agent05_exception_handler(app_instance: FastAPI) -> None:
    """Registers consistent ErrorResponse serialization for Agent05Error on any FastAPI app."""

    @app_instance.exception_handler(Agent05Error)
    async def agent05_exception_handler(request: Request, exc: Agent05Error):
        req_id = getattr(request.state, "request_id", None) or RequestIdService.generate_request_id()
        trace_id = getattr(request.state, "trace_id", None)
        traceparent = getattr(request.state, "traceparent", None)
        headers: dict[str, str] = {"X-Request-ID": req_id}
        if trace_id:
            headers["X-Trace-ID"] = trace_id
        if traceparent:
            headers["traceparent"] = traceparent
        if exc.retry_after_seconds is not None:
            headers["Retry-After"] = str(exc.retry_after_seconds)

        body = ErrorResponse(
            request_id=req_id,
            trace_id=trace_id,
            status="REJECTED",
            error=ErrorDetail(code=exc.code, message=exc.message, details=exc.details),
        )
        return JSONResponse(
            status_code=exc.http_status,
            content=body.model_dump(mode="json"),
            headers=headers,
        )


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    logger.info("Starting Agent 05 Query Intake & Validation service (%s)...", settings.AGENT_VERSION)
    Base.metadata.create_all(bind=sync_engine)
    yield
    logger.info("Shutting down Agent 05 Query Intake & Validation service.")


def create_app() -> FastAPI:
    application = FastAPI(
        title="Agent 05: Query Intake and Validation Agent",
        version=settings.AGENT_VERSION,
        description="Deterministic intake, authentication, conversation ownership, normalization, language detection, and rate limiting.",
        lifespan=lifespan,
    )
    application.add_middleware(RequestContextMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_agent05_exception_handler(application)
    application.include_router(chat_router, prefix="/api/v1")
    application.include_router(health_router, prefix="/api/v1")

    @application.get("/", summary="Agent 05 Service Metadata")
    async def root():
        return {
            "service": settings.SERVICE_NAME,
            "version": settings.AGENT_VERSION,
            "status": "active",
            "endpoints": {
                "chat_intake": "/api/v1/chat/messages",
                "conversations": "/api/v1/chat/conversations",
                "health_live": "/api/v1/agent5/health/live",
                "health_ready": "/api/v1/agent5/health/ready",
                "metrics": "/api/v1/agent5/metrics",
            },
        }

    return application


app = create_app()
