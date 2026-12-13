"""Chat API routes connecting user queries to multi-agent retrieval and synthesis."""
from typing import Any
from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel, Field

from multi_agent_rag.services.agent_01_document_ingestion.app.core.chat_orchestrator import (
    ChatOrchestrator,
)

router = APIRouter(prefix="/chat", tags=["Chat & Multi-Agent Q&A"])

orchestrator = ChatOrchestrator()


class ChatRequest(BaseModel):
    """Payload for submitting a chat query to the multi-agent system."""
    message: str = Field(..., min_length=1, description="User question or prompt")
    conversation_id: str | None = Field(default=None, description="Optional conversation tracking ID")
    document_id: str | None = Field(default=None, description="Scope query to specific document ID")
    agent_mode: str = Field(default="auto", description="auto, ingestion_specialist, or rag_qa")


class CitationItem(BaseModel):
    citation_id: str
    file_name: str
    page_number: int
    element_type: str
    snippet: str


class OrchestrationTraceItem(BaseModel):
    step: int
    agent_id: str
    agent_name: str
    action: str
    duration_ms: float
    details: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    """Response returned by the multi-agent orchestrator."""
    query: str
    response: str
    sources: list[CitationItem] = Field(default_factory=list)
    orchestration_trace: list[OrchestrationTraceItem] = Field(default_factory=list)
    latency_ms: float
    suggested_followups: list[str] = Field(default_factory=list)


@router.post("", response_model=ChatResponse, summary="Send message to Multi-Agent RAG Orchestrator")
async def send_chat_message(
    payload: ChatRequest,
    x_tenant_id: str = Header("default_tenant", alias="X-Tenant-ID"),
) -> ChatResponse:
    """Processes user query across Query Routing (Agent 4), Retrieval (Agent 5), and Grounded Synthesis (Agent 6)."""
    result = orchestrator.process_chat(
        message=payload.message,
        tenant_id=x_tenant_id,
        document_id=payload.document_id,
        agent_mode=payload.agent_mode,
    )
    return ChatResponse(**result)

