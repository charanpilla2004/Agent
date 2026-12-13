"""Routing Decision & Tenant Security Validator."""
from agents.agent_06_query_intent_routing.app.schemas.decomposition import QueryDecompositionResult
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import RAGFusionPlan
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.schemas.routing import RoutingDecision


class RoutingValidator:
    """Verifies tenant isolation and ACL invariants before Agent 06 returns an execution plan."""

    @staticmethod
    def validate(
        *,
        decision: RoutingDecision,
        security_context: AuthenticatedContext,
        decomp_res: QueryDecompositionResult,
        fusion_plan: RAGFusionPlan,
    ) -> RoutingDecision:
        warnings = list(decision.security_warnings)

        for sq in decomp_res.sub_queries:
            if sq.tenant_id != security_context.tenant_id or sq.user_id != security_context.user_id:
                raise PermissionError(
                    f"Security invariant violated: Sub-query '{sq.sub_query_id}' mismatched tenant/user identity."
                )

        for fq in fusion_plan.generated_search_queries:
            if fq.tenant_id != security_context.tenant_id:
                raise PermissionError(
                    f"Security invariant violated: RAG-Fusion query '{fq.query_id}' mismatched tenant identity."
                )

        if not decision.execution_plan.enforce_document_acl and security_context.enforce_document_acl:
            warnings.append("Forced enforce_document_acl=True on execution plan.")
            decision.execution_plan.enforce_document_acl = True

        decision.security_warnings = warnings
        return decision
