"""RAG-Fusion Planning Service wrapping Module 12 with latency tracking."""
import time
from typing import Optional

from agents.agent_06_query_intent_routing.app.rag_fusion.fusion_plan_builder import FusionPlanBuilder
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    DomainClassification,
    IntentClassification,
    QueryTypeClassification,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import QueryDecompositionResult
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import RAGFusionPlan
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.services.audit_service import AGENT6_LATENCY_SECONDS
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


class RAGFusionService:
    """Service entry-point for standalone or graph-based RAG-Fusion planning."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.builder = FusionPlanBuilder(llm_client=llm_client)

    def build_plan(
        self,
        *,
        query: str,
        security_context: AuthenticatedContext,
        intent_res: IntentClassification,
        query_type_res: QueryTypeClassification,
        domain_res: DomainClassification,
        retrieval_req: RetrievalRequirement,
        decomp_res: QueryDecompositionResult,
    ) -> RAGFusionPlan:
        t0 = time.perf_counter()
        plan = self.builder.build_plan(
            query=query,
            security_context=security_context,
            intent_res=intent_res,
            query_type_res=query_type_res,
            domain_res=domain_res,
            retrieval_req=retrieval_req,
            decomp_res=decomp_res,
        )
        AGENT6_LATENCY_SECONDS.labels(stage="rag_fusion").observe(time.perf_counter() - t0)
        return plan
