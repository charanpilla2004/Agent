"""Execution Plan Builder assembling the downstream orchestrator contract."""
from typing import Optional

from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import RAGFusionPlan
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    DecisionStatus,
    ExecutionPlanSummary,
    KnowledgeBaseResolution,
    RetrievalStrategy,
    RouteDecisionType,
    RoutingDecision,
    ToolResolution,
)


class ExecutionPlanBuilder:
    """Assembles the immutable ExecutionPlanSummary and RoutingDecision."""

    @staticmethod
    def build(
        *,
        route: RouteDecisionType,
        decision_status: DecisionStatus,
        strategy: RetrievalStrategy,
        security_context: AuthenticatedContext,
        kb_res: KnowledgeBaseResolution,
        tool_res: ToolResolution,
        fusion_plan: RAGFusionPlan,
        fallback_reason: Optional[str] = None,
        clarification_prompt: Optional[str] = None,
        fallback_response: Optional[str] = None,
    ) -> RoutingDecision:
        capabilities = ["dense", "sparse_bm25"]
        if fusion_plan.rrf_enabled:
            capabilities.append("rrf")
        if route == RouteDecisionType.NO_DOCUMENT_RETRIEVAL if hasattr(RouteDecisionType, "NO_DOCUMENT_RETRIEVAL") else False:
            capabilities = []

        if route in {RouteDecisionType.GENERAL_CONVERSATION, RouteDecisionType.ASK_CLARIFICATION, RouteDecisionType.REJECT_UNAUTHORIZED, RouteDecisionType.SAFE_FALLBACK}:
            doc_ids: list[str] = []
            kb_ids: list[str] = []
            colls: list[str] = []
        else:
            doc_ids = list(kb_res.authorized_document_ids)
            kb_ids = list(kb_res.knowledge_base_ids)
            colls = list(kb_res.vector_collections)

        plan = ExecutionPlanSummary(
            route=route,
            knowledge_base_ids=kb_ids,
            document_ids=doc_ids,
            vector_collections=colls,
            tool_ids=list(tool_res.eligible_tool_ids),
            retrieval_capabilities=capabilities,
            enforce_document_acl=security_context.enforce_document_acl,
            clarification_prompt=clarification_prompt,
            fallback_response=fallback_response,
        )
        return RoutingDecision(
            route=route,
            decision_status=decision_status,
            retrieval_strategy=strategy,
            fallback_reason=fallback_reason,
            execution_plan=plan,
        )
