"""In-Process Integration Facade Bridging Agents 07, 08, and 09 to Agent 10 Hybrid Fusion."""
from typing import Any, Dict, List, Optional
import uuid

from agents.agent_10_hybrid_retrieval_fusion.app.config.settings import settings
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import FusionAlgorithm, FusionRuntimeConfig
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_request import HybridFusionRequest
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_response import HybridFusionResponse
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.query_context import (
    FusionExecutionContext,
    QueryVariantInfo,
    RetrieverExecutionEnvelope,
)
from agents.agent_10_hybrid_retrieval_fusion.app.services.fusion_orchestrator import HybridFusionService
from agents.agent_10_hybrid_retrieval_fusion.app.services.result_collector import ResultCollector


class Agent10Interface:
    """Zero-HTTP in-process orchestrator adapter fusing Agent 08 Dense + Agent 09 Sparse results."""

    _default_service: Optional[HybridFusionService] = None

    @classmethod
    def get_service(cls) -> HybridFusionService:
        if cls._default_service is None:
            cls._default_service = HybridFusionService()
        return cls._default_service

    @classmethod
    def fuse_from_upstream(
        cls,
        *,
        validated_query: Any,
        routing_plan: Optional[Any] = None,
        transformation_plan: Optional[Any] = None,
        dense_response: Optional[Any] = None,
        sparse_response: Optional[Any] = None,
        fusion_config: Optional[FusionRuntimeConfig] = None,
        service: Optional[HybridFusionService] = None,
    ) -> HybridFusionResponse:
        tenant_id = str(getattr(validated_query, "tenant_id"))
        req_id = str(getattr(validated_query, "request_id"))
        trace_id = getattr(validated_query, "trace_id", None)
        user_id = str(getattr(validated_query, "user_id", "") or "")
        conv_id = str(getattr(validated_query, "conversation_id", "") or "")
        resolved_q = (
            getattr(transformation_plan, "resolved_query", None)
            if transformation_plan is not None
            else None
        )
        orig_q = str(resolved_q or getattr(validated_query, "normalized_query", None) or getattr(validated_query, "original_query", ""))

        raw_roles = getattr(validated_query, "user_roles", None)
        if not raw_roles:
            sr = getattr(validated_query, "user_role", None)
            raw_roles = [sr] if sr else ["user"]
        user_roles = tuple(str(r) for r in raw_roles if r)

        kb_ids: List[str] = []
        auth_docs: List[str] = []
        rrf_k = settings.RRF_K
        top_n = settings.DEFAULT_TOP_N

        if routing_plan is not None:
            ep = getattr(routing_plan, "execution_plan", None)
            rfp = getattr(routing_plan, "rag_fusion_plan", None)
            if ep is not None:
                kb_ids = list(getattr(ep, "knowledge_base_ids", []) or [])
                auth_docs = list(getattr(ep, "document_ids", []) or [])
            if rfp is not None:
                rrf_k = int(getattr(rfp, "rrf_k", rrf_k) or rrf_k)
                top_n = int(getattr(rfp, "final_top_k", top_n) or top_n)

        # Keep a generous fusion candidate pool (>= 25) so Agent 11 Cross-Encoder reranks both dense & exact BM25 hits
        top_n = max(int(top_n or 10), 25)

        # Build query variant provenance map from Agent 07 transformation_plan
        variants: List[QueryVariantInfo] = []
        variants_by_qid: Dict[str, QueryVariantInfo] = {}
        if transformation_plan is not None:
            for qrec in list(getattr(transformation_plan, "queries", []) or []):
                m_val = getattr(getattr(qrec, "transformation_method", None), "value", None) or str(
                    getattr(qrec, "transformation_method", "original")
                )
                subq_id = str(getattr(qrec, "parent_query_id", "") or "") if m_val.lower() in {"decomposition", "multi_hop"} else None
                vi = QueryVariantInfo(
                    query_id=str(qrec.query_id),
                    parent_query_id=str(getattr(qrec, "parent_query_id", "") or "") or None,
                    original_query_id=str(getattr(qrec, "original_query_id", "") or "") or None,
                    subquestion_id=subq_id or None,
                    query_text=str(qrec.query_text),
                    query_type=m_val.lower(),
                    is_hyde=(m_val.lower() == "hyde"),
                )
                variants.append(vi)
                variants_by_qid[vi.query_id] = vi
            for hp in list(getattr(transformation_plan, "hyde_passages", []) or []):
                vi = QueryVariantInfo(
                    query_id=str(hp.passage_id),
                    parent_query_id=str(getattr(hp, "parent_query_id", "") or "") or None,
                    original_query_id=str(getattr(hp, "original_query_id", "") or "") or None,
                    query_text=str(hp.hypothetical_text),
                    query_type="hyde",
                    is_hyde=True,
                )
                variants.append(vi)
                variants_by_qid[vi.query_id] = vi

        dense_items = []
        dense_env = RetrieverExecutionEnvelope(
            retriever="dense", execution_id=f"d_skip_{uuid.uuid4().hex[:6]}", status="NO_RESULTS"
        )
        if dense_response is not None:
            dense_items, dense_env = ResultCollector.adapt_agent08_dense(
                dense_response,
                variants_by_qid=variants_by_qid,
                default_exec_id=f"a8_{uuid.uuid4().hex[:8]}",
            )

        sparse_items = []
        sparse_env = RetrieverExecutionEnvelope(
            retriever="sparse", execution_id=f"s_skip_{uuid.uuid4().hex[:6]}", status="NO_RESULTS"
        )
        if sparse_response is not None:
            sparse_items, sparse_env = ResultCollector.adapt_agent09_sparse(
                sparse_response,
                variants_by_qid=variants_by_qid,
                default_exec_id=f"a9_{uuid.uuid4().hex[:8]}",
            )

        eff_cfg = fusion_config
        if eff_cfg is None:
            w_dense = settings.WEIGHT_DENSE
            w_sparse = settings.WEIGHT_SPARSE
            # Attenuate dense influence only if dense scores are near-orthogonal fallback noise (<0.15) while sparse has hits
            if dense_items and sparse_items:
                max_dense = max((float(getattr(d, "original_score", 0.0) or 0.0) for d in dense_items), default=0.0)
                if max_dense < 0.15:
                    w_dense = 0.15
                    w_sparse = 0.85
            eff_cfg = FusionRuntimeConfig(
                algorithm=FusionAlgorithm(settings.FUSION_ALGORITHM),
                rrf_k=rrf_k,
                dense_weight=w_dense,
                sparse_weight=w_sparse,
                top_n=top_n,
            )

        req = HybridFusionRequest(
            request_id=req_id,
            tenant_id=tenant_id,
            knowledge_base_ids=kb_ids,
            original_query=orig_q,
            query_variants=variants,
            dense_results=dense_items,
            sparse_results=sparse_items,
            dense_execution=dense_env,
            sparse_execution=sparse_env,
            fusion_config=eff_cfg,
            execution_context=FusionExecutionContext(
                trace_id=trace_id,
                user_id=user_id,
                user_roles=user_roles,
                conversation_id=conv_id,
                enforce_tenant_isolation=True,
                authorized_knowledge_base_ids=tuple(kb_ids),
                authorized_document_ids=tuple(auth_docs),
            ),
        )
        svc = service or cls.get_service()
        return svc.fuse(req, verified_tenant_id=tenant_id)
