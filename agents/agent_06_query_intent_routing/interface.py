"""In-process Python integration facade for Agent 06: Query Intent, Routing & Planning."""
from typing import List, Optional
from sqlalchemy.orm import Session

from database.connection import SyncSessionLocal
from agents.agent_06_query_intent_routing.app.schemas.request import (
    Agent6Request,
    ConversationTurn,
)
from agents.agent_06_query_intent_routing.app.schemas.response import Agent6Response
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient
from agents.agent_06_query_intent_routing.app.services.routing_service import RoutingService


class Agent06Interface:
    """In-process entrypoint connecting Agent 05 ValidatedQuery to Agent 06 Execution Planning."""

    @staticmethod
    def plan_from_validated_query(
        validated_query,
        *,
        db_session: Optional[Session] = None,
        conversation_context: Optional[List[ConversationTurn]] = None,
        document_id: Optional[str] = None,
        llm_client: Optional[StructuredLLMClient] = None,
    ) -> Agent6Response:
        own_session = db_session is None
        session = db_session or SyncSessionLocal()
        try:
            req = Agent6Request.from_validated_query(
                validated_query,
                conversation_context=conversation_context,
                document_id=document_id,
            )
            return RoutingService(db_session=session, llm_client=llm_client).route(req)
        finally:
            if own_session:
                session.close()

    @staticmethod
    def plan_request(
        request: Agent6Request,
        *,
        db_session: Optional[Session] = None,
        llm_client: Optional[StructuredLLMClient] = None,
    ) -> Agent6Response:
        own_session = db_session is None
        session = db_session or SyncSessionLocal()
        try:
            return RoutingService(db_session=session, llm_client=llm_client).route(request)
        finally:
            if own_session:
                session.close()
