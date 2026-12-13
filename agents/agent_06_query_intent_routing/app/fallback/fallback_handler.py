"""Module 15: Fail-Closed Fallback & Uncertainty Handler."""
from typing import Optional, Tuple

from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    DatabaseRequirement,
    IntentClassification,
    IntentType,
    QueryType,
    QueryTypeClassification,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    ConfidenceBand,
    ConfidenceResult,
    DecisionStatus,
    KnowledgeBaseResolution,
    RetrievalStrategy,
    RouteDecisionType,
    ToolResolution,
)


class FallbackHandler:
    """Evaluates security denials, missing resources, and low-confidence ambiguity."""

    @staticmethod
    def resolve(
        *,
        intent_res: IntentClassification,
        query_type_res: QueryTypeClassification,
        retrieval_req: RetrievalRequirement,
        db_req: DatabaseRequirement,
        api_req: APIToolRequirement,
        kb_res: KnowledgeBaseResolution,
        tool_res: ToolResolution,
        confidence: ConfidenceResult,
        strategy: RetrievalStrategy,
    ) -> Tuple[RouteDecisionType, DecisionStatus, RetrievalStrategy, Optional[str], Optional[str], Optional[str]]:
        """Returns (route, decision_status, strategy, fallback_reason, clarification_prompt, fallback_response)."""
        # 1. Greeting / Simple Conversational Fast-Path
        if query_type_res.query_type == QueryType.CONVERSATIONAL_QUERY and not retrieval_req.requires_document_retrieval and not db_req.requires_database_query and not api_req.requires_api_call:
            return (
                RouteDecisionType.GENERAL_CONVERSATION,
                DecisionStatus.READY,
                RetrievalStrategy.NO_DOCUMENT_RETRIEVAL,
                None,
                None,
                None,
            )

        # 2. Unauthorized Tool Access (fail closed)
        if tool_res.rejected_unauthorized_tools and not tool_res.eligible_tool_ids and not retrieval_req.requires_document_retrieval:
            return (
                RouteDecisionType.REJECT_UNAUTHORIZED,
                DecisionStatus.REJECTED,
                RetrievalStrategy.NO_DOCUMENT_RETRIEVAL,
                "TOOL_PERMISSION_DENIED",
                None,
                "You do not have permission to invoke the requested enterprise data tool.",
            )

        # 3. Document retrieval required, check authorized & indexed KB availability
        if retrieval_req.requires_document_retrieval and not kb_res.has_indexed_documents:
            # Hybrid fallback if structured tool IS available
            if (db_req.requires_database_query or api_req.requires_api_call) and tool_res.eligible_tool_ids:
                return (
                    RouteDecisionType.STRUCTURED_DATA_EXECUTION,
                    DecisionStatus.READY,
                    RetrievalStrategy.NO_DOCUMENT_RETRIEVAL,
                    kb_res.fallback_reason or "NO_INDEXED_DOCUMENTS_USING_STRUCTURED_TOOL",
                    None,
                    None,
                )

            if kb_res.excluded_unauthorized_count > 0:
                return (
                    RouteDecisionType.REJECT_UNAUTHORIZED,
                    DecisionStatus.REJECTED,
                    RetrievalStrategy.NO_DOCUMENT_RETRIEVAL,
                    "NO_AUTHORIZED_DOCUMENTS",
                    None,
                    "No authorized documents are accessible for your role in this tenant workspace.",
                )

            return (
                RouteDecisionType.SAFE_FALLBACK,
                DecisionStatus.FALLBACK,
                RetrievalStrategy.NO_DOCUMENT_RETRIEVAL,
                kb_res.fallback_reason or "NO_INDEXED_DOCUMENTS",
                None,
                "No indexed documents are currently available in your company workspace to answer this question.",
            )

        # 4. Structured SQL / API required without matching eligible tools
        if (db_req.requires_database_query or api_req.requires_api_call) and not tool_res.eligible_tool_ids:
            if retrieval_req.requires_document_retrieval and kb_res.has_indexed_documents:
                return (
                    RouteDecisionType.DOCUMENT_RETRIEVAL,
                    DecisionStatus.READY,
                    strategy,
                    tool_res.fallback_reason or "NO_MATCHING_TOOL_USING_DOCS",
                    None,
                    None,
                )
            return (
                RouteDecisionType.SAFE_FALLBACK,
                DecisionStatus.FALLBACK,
                RetrievalStrategy.NO_DOCUMENT_RETRIEVAL,
                tool_res.fallback_reason or "NO_MATCHING_TOOL",
                None,
                "No authorized structured database or API tool matches this request.",
            )

        # 5. Unknown intent or LOW confidence -> Ask Clarification
        if intent_res.intent == IntentType.UNKNOWN or confidence.band == ConfidenceBand.LOW:
            return (
                RouteDecisionType.ASK_CLARIFICATION,
                DecisionStatus.NEEDS_CLARIFICATION,
                RetrievalStrategy.NO_DOCUMENT_RETRIEVAL,
                "LOW_CONFIDENCE_OR_UNKNOWN_INTENT",
                "Could you clarify what company document, policy, or metric you would like to look up?",
                None,
            )

        # 6. Normal Ready Routes
        if (db_req.requires_database_query or api_req.requires_api_call) and retrieval_req.requires_document_retrieval:
            return (
                RouteDecisionType.HYBRID_EXECUTION,
                DecisionStatus.READY,
                strategy,
                kb_res.fallback_reason,
                None,
                None,
            )

        if db_req.requires_database_query or api_req.requires_api_call:
            return (
                RouteDecisionType.STRUCTURED_DATA_EXECUTION,
                DecisionStatus.READY,
                RetrievalStrategy.NO_DOCUMENT_RETRIEVAL,
                None,
                None,
                None,
            )

        return (
            RouteDecisionType.DOCUMENT_RETRIEVAL,
            DecisionStatus.READY,
            strategy,
            kb_res.fallback_reason,
            None,
            None,
        )
