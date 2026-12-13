"""Decomposition Service wrapping Module 11 with latency tracking."""
import time
from typing import List, Optional

from agents.agent_06_query_intent_routing.app.decomposition.query_decomposer import QueryDecomposer
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    ConversationSignal,
    DatabaseRequirement,
    DomainClassification,
    IntentClassification,
    MultiDocumentRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import QueryDecompositionResult
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.services.audit_service import AGENT6_LATENCY_SECONDS
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


class DecompositionService:
    """Service entry-point for standalone or graph-based query decomposition."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.decomposer = QueryDecomposer(llm_client=llm_client)

    def decompose(
        self,
        *,
        request_id: str,
        query: str,
        security_context: AuthenticatedContext,
        intent_res: IntentClassification,
        domain_res: DomainClassification,
        db_req: DatabaseRequirement,
        api_req: APIToolRequirement,
        multi_doc_req: MultiDocumentRequirement,
        conv_signal: ConversationSignal,
        kb_candidates: Optional[List[str]] = None,
    ) -> QueryDecompositionResult:
        t0 = time.perf_counter()
        result = self.decomposer.decompose(
            request_id=request_id,
            query=query,
            security_context=security_context,
            intent_res=intent_res,
            domain_res=domain_res,
            db_req=db_req,
            api_req=api_req,
            multi_doc_req=multi_doc_req,
            conv_signal=conv_signal,
            kb_candidates=kb_candidates,
        )
        AGENT6_LATENCY_SECONDS.labels(stage="decomposition").observe(time.perf_counter() - t0)
        return result
