"""Module 13: Retrieval Strategy Selector."""
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    DomainClassification,
    IntentClassification,
    IntentType,
    MultiDocumentRequirement,
    QueryTypeClassification,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import QueryDecompositionResult
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import RAGFusionPlan
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    ComplexityLevel,
    ComplexityResult,
    RetrievalStrategy,
)


class StrategySelector:
    """Deterministically selects the retrieval strategy based on query characteristics."""

    @staticmethod
    def select(
        *,
        intent_res: IntentClassification,
        query_type_res: QueryTypeClassification,
        domain_res: DomainClassification,
        retrieval_req: RetrievalRequirement,
        multi_doc_req: MultiDocumentRequirement,
        complexity: ComplexityResult,
        decomp_res: QueryDecompositionResult,
        fusion_plan: RAGFusionPlan,
    ) -> RetrievalStrategy:
        if not retrieval_req.requires_document_retrieval:
            return RetrievalStrategy.NO_DOCUMENT_RETRIEVAL

        if intent_res.intent in {IntentType.GREETING, IntentType.CONVERSATION}:
            return RetrievalStrategy.NO_DOCUMENT_RETRIEVAL

        has_decomp = decomp_res.decomposition_required and len(decomp_res.sub_queries) > 1
        has_fusion = fusion_plan.rag_fusion_required and len(fusion_plan.generated_search_queries) > 1

        if has_decomp and has_fusion:
            return RetrievalStrategy.DECOMPOSITION_WITH_RAG_FUSION

        if has_decomp:
            return RetrievalStrategy.QUERY_DECOMPOSITION

        if has_fusion:
            return RetrievalStrategy.RAG_FUSION

        if multi_doc_req.requires_multiple_documents:
            return RetrievalStrategy.MULTI_DOCUMENT_RETRIEVAL

        if query_type_res.requires_multi_workflow or complexity.level in {ComplexityLevel.MODERATE, ComplexityLevel.COMPLEX}:
            return RetrievalStrategy.HYBRID_DENSE_SPARSE

        return RetrievalStrategy.DIRECT_RETRIEVAL
