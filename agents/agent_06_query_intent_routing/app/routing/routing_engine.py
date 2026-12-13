"""Module 14/15: Routing Engine tying confidence, fallback, plan building & security validation."""
from typing import Optional

from agents.agent_06_query_intent_routing.app.fallback.confidence_evaluator import ConfidenceEvaluator
from agents.agent_06_query_intent_routing.app.fallback.fallback_handler import FallbackHandler
from agents.agent_06_query_intent_routing.app.routing.execution_plan_builder import ExecutionPlanBuilder
from agents.agent_06_query_intent_routing.app.routing.routing_validator import RoutingValidator
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    DatabaseRequirement,
    DomainClassification,
    IntentClassification,
    QueryTypeClassification,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import QueryDecompositionResult
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import RAGFusionPlan
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    ConfidenceResult,
    KnowledgeBaseResolution,
    RetrievalStrategy,
    RoutingDecision,
    ToolResolution,
)


class RoutingEngine:
    """Produces the validated RoutingDecision and ConfidenceResult."""

    @staticmethod
    def decide(
        *,
        security_context: AuthenticatedContext,
        intent_res: IntentClassification,
        query_type_res: QueryTypeClassification,
        domain_res: DomainClassification,
        retrieval_req: RetrievalRequirement,
        db_req: DatabaseRequirement,
        api_req: APIToolRequirement,
        decomp_res: QueryDecompositionResult,
        fusion_plan: RAGFusionPlan,
        kb_res: KnowledgeBaseResolution,
        tool_res: ToolResolution,
        strategy: RetrievalStrategy,
    ) -> tuple[RoutingDecision, ConfidenceResult]:
        confidence = ConfidenceEvaluator.evaluate(
            intent_res=intent_res,
            query_type_res=query_type_res,
            domain_res=domain_res,
            retrieval_req=retrieval_req,
            decomp_res=decomp_res,
            fusion_plan=fusion_plan,
            kb_res=kb_res,
        )

        route, dec_status, final_strategy, fallback_reason, clar_prompt, fallback_resp = FallbackHandler.resolve(
            intent_res=intent_res,
            query_type_res=query_type_res,
            retrieval_req=retrieval_req,
            db_req=db_req,
            api_req=api_req,
            kb_res=kb_res,
            tool_res=tool_res,
            confidence=confidence,
            strategy=strategy,
        )

        decision = ExecutionPlanBuilder.build(
            route=route,
            decision_status=dec_status,
            strategy=final_strategy,
            security_context=security_context,
            kb_res=kb_res,
            tool_res=tool_res,
            fusion_plan=fusion_plan,
            fallback_reason=fallback_reason,
            clarification_prompt=clar_prompt,
            fallback_response=fallback_resp,
        )

        validated = RoutingValidator.validate(
            decision=decision,
            security_context=security_context,
            decomp_res=decomp_res,
            fusion_plan=fusion_plan,
        )
        return validated, confidence
