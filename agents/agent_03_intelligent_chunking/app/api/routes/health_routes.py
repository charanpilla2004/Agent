"""Health and readiness routes for Agent 03."""
from fastapi import APIRouter

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("", summary="Agent 03 Health Check")
async def health_check():
    return {
        "status": "healthy",
        "service": "agent_03_intelligent_chunking",
        "version": "1.0.0",
        "stages": 9,
        "supported_strategies": [
            "RECURSIVE",
            "STRUCTURE_AWARE",
            "SENTENCE_BASED",
            "SEMANTIC",
            "TABLE_AWARE",
            "CODE_AWARE",
        ],
    }

