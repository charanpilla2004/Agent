"""Module 2: Execution-oriented Query Type Classifier (decoupled from Intent)."""
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    ClassificationMethod,
    DatabaseRequirement,
    IntentClassification,
    IntentType,
    MultiDocumentRequirement,
    QueryType,
    QueryTypeClassification,
    RetrievalRequirement,
)


class QueryTypeClassifier:
    """Maps intent + resource requirements to canonical execution QueryType."""

    @staticmethod
    def classify(
        *,
        intent_res: IntentClassification,
        retrieval_req: RetrievalRequirement,
        db_req: DatabaseRequirement,
        api_req: APIToolRequirement,
        multi_doc_req: MultiDocumentRequirement,
    ) -> QueryTypeClassification:
        need_vec = retrieval_req.requires_document_retrieval
        need_sql = db_req.requires_database_query
        need_api = api_req.requires_api_call

        if intent_res.intent in {IntentType.GREETING, IntentType.CONVERSATION} and not need_vec and not need_sql and not need_api:
            return QueryTypeClassification(
                query_type=QueryType.CONVERSATIONAL_QUERY,
                requires_vector_retrieval=False,
                requires_sql_access=False,
                requires_api_access=False,
                requires_multi_workflow=False,
                conversation_only=True,
                confidence=intent_res.confidence,
                method=ClassificationMethod.RULE_BASED,
                reason="Conversational or greeting input requires no retrieval or tool execution.",
            )

        if intent_res.intent == IntentType.UNKNOWN and not need_vec and not need_sql and not need_api:
            return QueryTypeClassification(
                query_type=QueryType.UNKNOWN_QUERY,
                confidence=0.45,
                method=ClassificationMethod.FALLBACK,
                reason="Unable to map unknown intent to an execution workflow.",
            )

        # Hybrid: combined document retrieval + SQL/API
        if (need_vec and need_sql) or (need_vec and need_api) or (need_sql and need_api):
            return QueryTypeClassification(
                query_type=QueryType.HYBRID_QUERY,
                requires_vector_retrieval=need_vec,
                requires_sql_access=need_sql,
                requires_api_access=need_api,
                requires_multi_workflow=True,
                confidence=round(max(retrieval_req.confidence, db_req.confidence, api_req.confidence), 3),
                method=ClassificationMethod.HYBRID,
                reason="Requires combined document retrieval and structured/API execution.",
            )

        if need_api or intent_res.intent == IntentType.ACTION_REQUEST:
            return QueryTypeClassification(
                query_type=QueryType.API_QUERY if "fetch" in api_req.reason.lower() else QueryType.ACTION_QUERY,
                requires_api_access=True,
                confidence=max(0.82, api_req.confidence),
                method=ClassificationMethod.RULE_BASED,
                reason="Requires authorized external/internal API execution.",
            )

        if need_sql or intent_res.intent in {IntentType.STRUCTURED_DATA_QUERY, IntentType.AGGREGATION}:
            return QueryTypeClassification(
                query_type=QueryType.DATABASE_QUERY,
                requires_sql_access=True,
                confidence=max(0.85, db_req.confidence),
                method=ClassificationMethod.RULE_BASED,
                reason="Requires structured database/SQL tool execution.",
            )

        if multi_doc_req.requires_multiple_documents:
            return QueryTypeClassification(
                query_type=QueryType.MULTI_DOCUMENT_QUERY,
                requires_vector_retrieval=True,
                requires_multi_workflow=True,
                confidence=round(max(multi_doc_req.confidence, retrieval_req.confidence), 3),
                method=ClassificationMethod.HYBRID,
                reason=multi_doc_req.reason or "Requires synthesizing evidence across multiple documents.",
            )

        if intent_res.intent in {IntentType.COMPARISON, IntentType.REPORT_GENERATION}:
            return QueryTypeClassification(
                query_type=QueryType.ANALYTICAL_QUERY,
                requires_vector_retrieval=need_vec,
                confidence=intent_res.confidence,
                method=ClassificationMethod.HYBRID,
                reason="Analytical comparison or report generation workflow.",
            )

        if need_vec:
            return QueryTypeClassification(
                query_type=QueryType.DOCUMENT_QUERY,
                requires_vector_retrieval=True,
                confidence=retrieval_req.confidence,
                method=ClassificationMethod.HYBRID,
                reason="Single-workflow document retrieval query.",
            )

        return QueryTypeClassification(
            query_type=QueryType.CONVERSATIONAL_QUERY,
            conversation_only=True,
            confidence=0.72,
            method=ClassificationMethod.FALLBACK,
            reason="General knowledge or non-document query routed to conversation response.",
        )
