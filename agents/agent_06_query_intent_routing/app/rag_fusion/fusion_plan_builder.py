"""Module 12.4: Parallel Retrieval Plan Builder for RAG-Fusion."""
from typing import Optional

from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.rag_fusion.fusion_eligibility import FusionEligibilityDetector
from agents.agent_06_query_intent_routing.app.rag_fusion.multi_query_generator import MultiQueryGenerator
from agents.agent_06_query_intent_routing.app.rag_fusion.query_generator_validator import QueryGeneratorValidator
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    DomainClassification,
    IntentClassification,
    QueryTypeClassification,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import QueryDecompositionResult
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import (
    GeneratedSearchQuery,
    RAGFusionPlan,
)
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


class FusionPlanBuilder:
    """Builds the RAG-Fusion multi-query + downstream RRF specification without running searches."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.generator = MultiQueryGenerator(llm_client=llm_client)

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
        eligible, reason = FusionEligibilityDetector.is_eligible(
            query=query,
            intent_res=intent_res,
            query_type_res=query_type_res,
            retrieval_req=retrieval_req,
            decomp_res=decomp_res,
        )

        if not eligible:
            return RAGFusionPlan(
                rag_fusion_required=False,
                eligibility_reason=reason,
                original_query_included=bool(retrieval_req.requires_document_retrieval),
                generated_search_queries=[],
                rrf_enabled=False,
                rrf_k=settings.RAG_FUSION_RRF_K,
                per_query_top_k=settings.RAG_FUSION_TOP_K,
                final_top_k=settings.RAG_FUSION_TOP_K,
                confidence=0.95,
            )

        try:
            raw_queries, fallback = self.generator.generate(
                query=query,
                security_context=security_context,
                domain_res=domain_res,
                decomp_res=decomp_res,
            )
            validated, warnings = QueryGeneratorValidator.validate(
                original_query=query,
                generated_queries=raw_queries,
                security_context=security_context,
            )
            return RAGFusionPlan(
                rag_fusion_required=len(validated) > 1,
                eligibility_reason=reason,
                original_query_included=any(q.is_original for q in validated),
                generated_search_queries=validated,
                rrf_enabled=len(validated) > 1,
                rrf_k=settings.RAG_FUSION_RRF_K,
                per_query_top_k=settings.RAG_FUSION_TOP_K,
                final_top_k=settings.RAG_FUSION_TOP_K,
                deduplicate_chunks=True,
                compatible_retrievers=["dense", "sparse_bm25", "hybrid_dense_sparse"],
                confidence=0.88 if not warnings else 0.78,
                fallback_applied=fallback,
            )
        except Exception as exc:
            # Safe fallback to original query only
            orig = GeneratedSearchQuery(
                query_id="RF-001",
                query_text=query,
                is_original=True,
                generation_method="ORIGINAL",
                domain=domain_res.domain.value,
                tenant_id=security_context.tenant_id,
            )
            return RAGFusionPlan(
                rag_fusion_required=False,
                eligibility_reason=f"RAG-Fusion generation failed ({exc}); fell back to original query.",
                original_query_included=True,
                generated_search_queries=[orig],
                rrf_enabled=False,
                rrf_k=settings.RAG_FUSION_RRF_K,
                per_query_top_k=settings.RAG_FUSION_TOP_K,
                final_top_k=settings.RAG_FUSION_TOP_K,
                confidence=0.65,
                fallback_applied=True,
            )
