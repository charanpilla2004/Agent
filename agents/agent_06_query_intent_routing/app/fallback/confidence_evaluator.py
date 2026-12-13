"""Module 14: Multi-Dimension Confidence Evaluator (non-averaging bottleneck-aware scoring)."""
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    DomainClassification,
    IntentClassification,
    QueryTypeClassification,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import QueryDecompositionResult
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import RAGFusionPlan
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    ConfidenceBand,
    ConfidenceResult,
    KnowledgeBaseResolution,
)


class ConfidenceEvaluator:
    """Evaluates per-stage confidence and computes decision band without blind arithmetic averaging."""

    @staticmethod
    def evaluate(
        *,
        intent_res: IntentClassification,
        query_type_res: QueryTypeClassification,
        domain_res: DomainClassification,
        retrieval_req: RetrievalRequirement,
        decomp_res: QueryDecompositionResult,
        fusion_plan: RAGFusionPlan,
        kb_res: KnowledgeBaseResolution,
    ) -> ConfidenceResult:
        kb_conf = (
            kb_res.confidence
            if retrieval_req.requires_document_retrieval
            else 1.0
        )

        # Bottleneck-weighted overall signal: intent & execution type dominate; KB resolution governs retrieval
        critical_signals = [intent_res.confidence, query_type_res.confidence]
        if retrieval_req.requires_document_retrieval:
            if kb_res.has_indexed_documents:
                critical_signals.append(max(domain_res.confidence, kb_conf))
            else:
                critical_signals.append(kb_conf)

        if decomp_res.decomposition_required:
            critical_signals.append(decomp_res.confidence)
        if fusion_plan.rag_fusion_required:
            critical_signals.append(fusion_plan.confidence)

        # Harmonic/bottleneck blend (minimum critical component weighs 60%, weighted median 40%)
        min_sig = min(critical_signals)
        sorted_sigs = sorted(critical_signals)
        median_sig = sorted_sigs[len(sorted_sigs) // 2]
        overall = round(0.6 * min_sig + 0.4 * median_sig, 3)

        if overall >= settings.AGENT_6_CONFIDENCE_HIGH:
            band = ConfidenceBand.HIGH
        elif overall >= settings.AGENT_6_CONFIDENCE_MEDIUM:
            band = ConfidenceBand.MEDIUM
        else:
            band = ConfidenceBand.LOW

        return ConfidenceResult(
            intent=round(intent_res.confidence, 3),
            query_type=round(query_type_res.confidence, 3),
            domain=round(domain_res.confidence, 3),
            decomposition=round(decomp_res.confidence, 3),
            query_generation=round(fusion_plan.confidence, 3),
            knowledge_base_resolution=round(kb_conf, 3),
            overall=overall,
            band=band,
        )
