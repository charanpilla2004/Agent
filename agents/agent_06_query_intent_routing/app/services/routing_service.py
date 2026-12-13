"""Primary Routing Service executing the Agent 06 LangGraph workflow and audit logging."""
import time
from typing import Optional
from sqlalchemy.orm import Session

from agents.agent_06_query_intent_routing.app.orchestration.graph import build_agent6_workflow
from agents.agent_06_query_intent_routing.app.orchestration.nodes import Agent6GraphNodes
from agents.agent_06_query_intent_routing.app.registry.metadata_registry_client import MetadataRegistryClient
from agents.agent_06_query_intent_routing.app.schemas.request import Agent6Request
from agents.agent_06_query_intent_routing.app.schemas.response import Agent6Response
from agents.agent_06_query_intent_routing.app.services.audit_service import AuditService
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient
from agents.agent_06_query_intent_routing.app.tools.tool_registry import ToolRegistry
from agents.agent_05_query_intake_validation.app.middleware.tracing import start_otel_span


class RoutingService:
    """Executes end-to-end Agent 06 classification, decomposition, RAG-Fusion & routing."""

    def __init__(
        self,
        *,
        db_session: Optional[Session] = None,
        llm_client: Optional[StructuredLLMClient] = None,
        registry_client: Optional[MetadataRegistryClient] = None,
        tool_registry: Optional[ToolRegistry] = None,
    ):
        self.db_session = db_session
        self.nodes = Agent6GraphNodes(
            db_session=db_session,
            llm_client=llm_client,
            registry_client=registry_client,
            tool_registry=tool_registry,
        )
        self.workflow = build_agent6_workflow(self.nodes)
        self.audit = AuditService(db_session=db_session)

    def route(self, request: Agent6Request) -> Agent6Response:
        """Executes the conditional graph and records privacy-preserving audit metrics."""
        with start_otel_span(
            "agent_06.query_routing",
            attributes={"agent": "agent_06", "tenant_id": request.tenant_id},
        ):
            final_state = self.workflow.invoke(
                {
                    "request": request,
                    "started_at_perf": time.perf_counter(),
                    "node_trace": [],
                }
            )
            response: Agent6Response = final_state["response"]
            self.audit.record(response)
            return response
