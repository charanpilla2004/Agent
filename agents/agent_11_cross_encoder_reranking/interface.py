"""In-Process Integration Facade Bridging Agent 10 Fusion Output to Agent 11 Reranking."""
from typing import Any, Dict, List, Optional

from agents.agent_11_cross_encoder_reranking.app.config.settings import settings
from agents.agent_11_cross_encoder_reranking.app.schemas.input_schema import (
    RerankCandidateInput,
    RerankConfigInput,
    RerankRequest,
)
from agents.agent_11_cross_encoder_reranking.app.schemas.output_schema import RerankResponse
from agents.agent_11_cross_encoder_reranking.app.services.reranker_service import RerankerService


class Agent11Interface:
    """Adapts Agent 10 HybridFusionResponse cleanly into Agent 11 RerankerService."""

    _default_service: Optional[RerankerService] = None

    @classmethod
    def get_service(cls) -> RerankerService:
        if cls._default_service is None:
            cls._default_service = RerankerService()
        return cls._default_service

    @classmethod
    def rerank_from_upstream(
        cls,
        *,
        validated_query: Any,
        fusion_response: Any,
        routing_plan: Optional[Any] = None,
        transformation_plan: Optional[Any] = None,
        enabled: bool = settings.AGENT_11_ENABLED,
        top_n: Optional[int] = None,
        model_id: Optional[str] = None,
        service: Optional[RerankerService] = None,
    ) -> RerankResponse:
        tenant_id = str(getattr(validated_query, "tenant_id"))
        req_id = str(getattr(validated_query, "request_id"))
        trace_id = getattr(validated_query, "trace_id", None)
        resolved_q = (
            getattr(transformation_plan, "resolved_query", None)
            if transformation_plan is not None
            else None
        )
        orig_query = str(
            resolved_q
            or getattr(validated_query, "original_query", None)
            or getattr(validated_query, "normalized_query", "")
        )

        kb_ids: List[str] = []
        auth_docs: List[str] = []
        query_type: Optional[str] = None
        if routing_plan is not None:
            cls_sum = getattr(routing_plan, "classification", None)
            ep = getattr(routing_plan, "execution_plan", None)
            if cls_sum is not None:
                query_type = getattr(cls_sum, "intent", None)
            if ep is not None:
                kb_ids = list(getattr(ep, "knowledge_base_ids", []) or [])
                auth_docs = list(getattr(ep, "document_ids", []) or [])
                caps = [str(c).lower() for c in (getattr(ep, "retrieval_capabilities", None) or [])]
                if caps and "skip_rerank" in caps:
                    enabled = False

        subqueries: Dict[str, str] = {}
        if transformation_plan is not None:
            for qrec in list(getattr(transformation_plan, "queries", []) or []):
                subqueries[str(qrec.query_id)] = str(qrec.query_text)

        fused_candidates = list(getattr(fusion_response, "candidates", []) or [])
        rerank_inputs: List[RerankCandidateInput] = []
        for fc in fused_candidates:
            ranks = dict(getattr(fc, "original_ranks", {}) or {})
            scores = dict(getattr(fc, "original_scores", {}) or {})
            meta = dict(getattr(fc, "source_metadata", {}) or {})
            meta.setdefault("document_name", meta.get("document_name"))
            rerank_inputs.append(
                RerankCandidateInput(
                    chunk_id=fc.chunk_id,
                    parent_chunk_id=fc.parent_chunk_id,
                    document_id=fc.document_id,
                    tenant_id=fc.tenant_id,
                    knowledge_base_id=fc.knowledge_base_id,
                    document_version=int(fc.document_version or 1),
                    chunk_version=str(fc.chunk_version or "v1"),
                    text=fc.parent_text or fc.text,
                    parent_text=fc.parent_text,
                    fusion_score=float(fc.fusion_score),
                    fusion_rank=int(fc.final_rank),
                    dense_rank=ranks.get("dense"),
                    sparse_rank=ranks.get("sparse"),
                    dense_score=scores.get("dense"),
                    sparse_score=scores.get("sparse"),
                    retrieval_sources=list(getattr(fc, "retrieval_sources", []) or []),
                    query_ids=list(getattr(fc, "query_ids", []) or []),
                    subquestion_ids=list(getattr(fc, "subquestion_ids", []) or []),
                    hyde_assisted=bool(getattr(fc, "hyde_assisted", False)),
                    metadata=meta,
                )
            )

        eff_top_n = top_n
        if eff_top_n is None:
            is_agg_q = any(
                kw in orig_query.lower()
                for kw in ("how many", "count ", "list all", "all technologies", "all skills", "compare", "comparison")
            )
            eff_top_n = max(settings.DEFAULT_TOP_N, 12 if is_agg_q else 10)
        req = RerankRequest(
            request_id=req_id,
            tenant_id=tenant_id,
            trace_id=trace_id,
            original_query=orig_query,
            query_type=query_type,
            subqueries=subqueries,
            knowledge_base_ids=kb_ids,
            candidates=rerank_inputs,
            authorized_document_ids=auth_docs,
            config=RerankConfigInput(
                enabled=enabled,
                model_id=model_id or settings.DEFAULT_MODEL_ID,
                top_n=eff_top_n,
            ),
        )
        svc = service or cls.get_service()
        return svc.rerank(req, verified_tenant_id=tenant_id)
