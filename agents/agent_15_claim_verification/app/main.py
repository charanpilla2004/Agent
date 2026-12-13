"""Standalone FastAPI Entrypoint for Agent 15 — Claim & Citation Verification Agent."""
from fastapi import FastAPI

from agents.agent_15_claim_verification.app.api.routes.health import health_router
from agents.agent_15_claim_verification.app.api.routes.verification import router as verification_router
from agents.agent_15_claim_verification.app.config import settings


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.SERVICE_NAME,
        version=settings.VERIFICATION_VERSION,
        description="Production Claim-Level Factuality, Numerical, Temporal, Exception & Citation Verification Agent",
    )
    application.include_router(health_router)
    application.include_router(verification_router, prefix="/api/v1")
    return application


app = create_app()
