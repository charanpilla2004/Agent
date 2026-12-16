"""In-Process Integration Facade Bridging Agents 5–11 to Agent 12 & Coordinating Bounded Adaptive Loops."""
import time
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from database.models import DocumentMetadataRegistryModel
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import (
    Agent12EvaluateRequest,
    DecompositionComponentInput,
    EvidenceItemInput,
    ExecutionConstraintsInput,
    QueryVariantInput,
    RetrievalRoundHistoryItem,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import (
    Agent12EvaluateResponse,
    EvaluationDecision,
)
from agents.agent_12_evidence_evaluation_adaptive.app.services.evaluation_service import EvidenceEvaluationService
from agents.agent_12_evidence_evaluation_adaptive.app.services.retrieval_retry_manager import hash_query_text


class Agent12Interface:
    """Zero-HTTP orchestrator facade translating Agent 5/6/7/10/11 contracts into Agent 12 evaluations."""

    _default_service: Optional[EvidenceEvaluationService] = None

    @classmethod
    def get_service(cls) -> EvidenceEvaluationService:
        if cls._default_service is None:
            cls._default_service = EvidenceEvaluationService()
        return cls._default_service

    @classmethod
    def _load_doc_registry_metadata(
        cls,
        *,
        tenant_id: str,
        doc_ids: List[str],
        db_session: Optional[Session],
    ) -> Dict[str, Dict[str, Any]]:
        if not db_session or not doc_ids:
            return {}
        try:
            rows = (
                db_session.query(DocumentMetadataRegistryModel)
                .filter(
                    DocumentMetadataRegistryModel.tenant_id == tenant_id,
                    DocumentMetadataRegistryModel.document_id.in_(doc_ids),
                )
                .all()
            )
            meta_map: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                meta_map[r.document_id] = {
                    "document_type": r.document_type,
                    "document_status": "ACTIVE" if r.is_active else "ARCHIVED",
                    "approval_status": "APPROVED" if r.is_active else "UNAPPROVED",
                    "authority_level": r.document_type.upper() if r.document_type else None,
                    "document_version": r.version,
                    "latest_version": r.version,
                    "created_at": r.created_at.isoformat() if getattr(r, "created_at", None) else None,
                }
            return meta_map
        except Exception:
            return {}

    @classmethod
    def evaluate_from_upstream(
        cls,
        *,
        validated_query: Any,
        routing_plan: Optional[Any] = None,
        transformation_plan: Optional[Any] = None,
        fusion_response: Optional[Any] = None,
        rerank_response: Optional[Any] = None,
        db_session: Optional[Session] = None,
        retrieval_round: int = 1,
        retrieval_history: Optional[List[RetrievalRoundHistoryItem]] = None,
        previous_evaluations: Optional[List[Dict[str, Any]]] = None,
        elapsed_ms_so_far: float = 0.0,
        max_rounds: int = 3,
        service: Optional[EvidenceEvaluationService] = None,
    ) -> Agent12EvaluateResponse:
        tenant_id = str(getattr(validated_query, "tenant_id"))
        req_id = str(getattr(validated_query, "request_id"))
        user_id = getattr(validated_query, "user_id", None)
        conv_id = getattr(validated_query, "conversation_id", None)
        trace_id = getattr(validated_query, "trace_id", None)
        resolved_tp_q = (
            getattr(transformation_plan, "resolved_query", None)
            if transformation_plan is not None
            else None
        )
        orig_query = str(
            resolved_tp_q
            or getattr(validated_query, "normalized_query", None)
            or getattr(validated_query, "original_query", "")
        )

        # Build query variants & decomposition from Agent 07 (or Agent 06 fallback)
        query_variants: List[QueryVariantInput] = []
        decomp_components: List[DecompositionComponentInput] = []

        if transformation_plan is not None:
            for qrec in list(getattr(transformation_plan, "queries", []) or []):
                query_variants.append(
                    QueryVariantInput(
                        query_id=str(qrec.query_id),
                        query_text=str(qrec.query_text),
                        method=str(getattr(qrec, "method", "original")),
                        subquestion_id=getattr(qrec, "parent_query_id", None),
                    )
                )
                if str(getattr(qrec, "method", "")).lower() in ("decomposition", "multi_hop"):
                    decomp_components.append(
                        DecompositionComponentInput(
                            component_id=str(qrec.query_id),
                            question_text=str(qrec.query_text),
                            criticality="required",
                        )
                    )

        domain_val = None
        intent_val = None
        kb_ids: List[str] = []
        if routing_plan is not None:
            cls_sum = getattr(routing_plan, "classification", None)
            ep = getattr(routing_plan, "execution_plan", None)
            if cls_sum is not None:
                domain_val = getattr(cls_sum, "domain", None)
                intent_val = getattr(cls_sum, "intent", None)
            if ep is not None:
                kb_ids = list(getattr(ep, "knowledge_base_ids", []) or [])
            if not decomp_components:
                dec_plan = getattr(routing_plan, "decomposition_plan", None)
                for idx, subq in enumerate(list(getattr(dec_plan, "sub_queries", []) or [])):
                    txt = getattr(subq, "query_text", None) or str(subq)
                    if txt:
                        decomp_components.append(
                            DecompositionComponentInput(
                                component_id=f"A6-SUB-{idx + 1}",
                                question_text=txt,
                                criticality="required",
                            )
                        )

        evidence_items: List[EvidenceItemInput] = []
        r11_results = list(getattr(rerank_response, "results", []) or []) if rerank_response is not None else []
        f10_results = list(getattr(fusion_response, "candidates", []) or []) if fusion_response is not None else []

        if r11_results:
            for cand in r11_results:
                smeta = dict(getattr(cand, "metadata", {}) or {})
                orig_scores = getattr(cand, "original_scores", None)
                rerank_det = getattr(cand, "reranking", None)
                evidence_items.append(
                    EvidenceItemInput(
                        chunk_id=cand.chunk_id,
                        parent_chunk_id=cand.parent_chunk_id,
                        document_id=cand.document_id,
                        tenant_id=cand.tenant_id,
                        knowledge_base_id=smeta.get("knowledge_base_id"),
                        chunk_text=cand.text,
                        retrieval_score=getattr(orig_scores, "dense_score", None) or getattr(orig_scores, "sparse_score", None),
                        fusion_score=getattr(orig_scores, "fusion_score", None),
                        reranking_score=getattr(rerank_det, "normalized_score", None) if rerank_det else None,
                        reranker_raw_score=getattr(rerank_det, "raw_score", None) if rerank_det else None,
                        retrieval_source=",".join(cand.retrieval_sources) if cand.retrieval_sources else "hybrid",
                        retrieval_sources=list(cand.retrieval_sources or []),
                        query_ids=list(cand.query_ids or []),
                        subquestion_ids=list(cand.subquestion_ids or []),
                        document_version=smeta.get("document_version"),
                        document_type=smeta.get("document_type"),
                        document_status=smeta.get("document_status"),
                        approval_status=smeta.get("approval_status"),
                        authority_level=smeta.get("authority_level"),
                        effective_from=smeta.get("effective_from"),
                        effective_to=smeta.get("effective_to"),
                        created_at=smeta.get("created_at"),
                        updated_at=smeta.get("updated_at"),
                        page_number=smeta.get("page_number"),
                        section_metadata={
                            "section_title": smeta.get("section_title"),
                            "section_path": smeta.get("section_path") or smeta.get("section_title"),
                            "document_name": smeta.get("document_name"),
                        },
                        source_metadata=smeta,
                    )
                )
        elif f10_results:
            for cand in f10_results:
                smeta = dict(getattr(cand, "source_metadata", {}) or {})
                evidence_items.append(
                    EvidenceItemInput(
                        chunk_id=cand.chunk_id,
                        parent_chunk_id=cand.parent_chunk_id,
                        document_id=cand.document_id,
                        tenant_id=cand.tenant_id,
                        knowledge_base_id=cand.knowledge_base_id,
                        chunk_text=cand.parent_text or cand.text,
                        fusion_score=float(cand.fusion_score),
                        retrieval_source=",".join(cand.retrieval_sources) if cand.retrieval_sources else "hybrid",
                        retrieval_sources=list(cand.retrieval_sources or []),
                        query_ids=list(cand.query_ids or []),
                        subquestion_ids=list(cand.subquestion_ids or []),
                        document_version=cand.document_version,
                        page_number=smeta.get("page_number"),
                        section_metadata={"section_title": smeta.get("section_title"), "document_name": smeta.get("document_name")},
                        source_metadata=smeta,
                    )
                )

        doc_ids = list({e.document_id for e in evidence_items})
        doc_meta_map = cls._load_doc_registry_metadata(
            tenant_id=tenant_id,
            doc_ids=doc_ids,
            db_session=db_session,
        )

        raw_roles = getattr(validated_query, "user_roles", None)
        if not raw_roles:
            sr = getattr(validated_query, "user_role", None)
            raw_roles = [sr] if sr else ["user"]

        req = Agent12EvaluateRequest(
            request_id=req_id,
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conv_id,
            original_query=orig_query,
            query_variants=query_variants,
            query_decomposition=decomp_components,
            retrieved_evidence=evidence_items,
            knowledge_base_ids=kb_ids,
            document_metadata=doc_meta_map,
            retrieval_round=retrieval_round,
            previous_evaluation_results=list(previous_evaluations or []),
            retrieval_history=list(retrieval_history or []),
            execution_constraints=ExecutionConstraintsInput(max_retrieval_rounds=max_rounds),
            domain=domain_val,
            intent=intent_val,
            user_roles=[str(r) for r in raw_roles if r],
            elapsed_ms_so_far=elapsed_ms_so_far,
            trace_id=trace_id,
        )

        svc = service or cls.get_service()
        return svc.evaluate(
            req,
            verified_tenant_id=tenant_id,
            validated_query_obj=validated_query,
            routing_plan_obj=routing_plan,
            db_session=db_session,
        )

    @classmethod
    def evaluate_elements_fallback(
        cls,
        *,
        request_id: str,
        tenant_id: str,
        query: str,
        elements: List[Dict[str, Any]],
        db_session: Optional[Session] = None,
        service: Optional[EvidenceEvaluationService] = None,
    ) -> Agent12EvaluateResponse:
        """Evaluates SQLite fallback elements cleanly through Agent 12 security & sufficiency gates."""
        evidence_items = [
            EvidenceItemInput(
                chunk_id=str(el.get("chunk_id") or el.get("element_id") or f"EL-{idx}"),
                document_id=str(el.get("document_id") or "DOC-UNKNOWN"),
                tenant_id=str(el.get("tenant_id") or tenant_id),
                chunk_text=str(el.get("text") or ""),
                retrieval_score=float(el.get("score") or 0.8),
                retrieval_source="sqlite_fallback",
                page_number=int(el.get("page_number") or 1),
                section_metadata={
                    "document_name": el.get("file_name"),
                    "section_title": el.get("section_title"),
                },
            )
            for idx, el in enumerate(elements)
            if el.get("text")
        ]
        doc_ids = list({e.document_id for e in evidence_items})
        doc_meta_map = cls._load_doc_registry_metadata(
            tenant_id=tenant_id,
            doc_ids=doc_ids,
            db_session=db_session,
        )
        req = Agent12EvaluateRequest(
            request_id=f"{request_id}-FALLBACK",
            tenant_id=tenant_id,
            original_query=query,
            retrieved_evidence=evidence_items,
            document_metadata=doc_meta_map,
            retrieval_round=1,
            execution_constraints=ExecutionConstraintsInput(max_retrieval_rounds=1),
        )
        svc = service or cls.get_service()
        return svc.evaluate(req, verified_tenant_id=tenant_id, db_session=db_session)

    @classmethod
    def run_adaptive_retrieval_cycle(
        cls,
        *,
        validated_query: Any,
        routing_plan: Any,
        transformation_plan: Any,
        agent8_plan: Any,
        agent9_plan: Any,
        agent10_plan: Any,
        agent11_plan: Any,
        db_session: Optional[Session] = None,
        document_id: Optional[str] = None,
        max_rounds: int = 2,
    ) -> Tuple[Any, Any, Any, Any, Any, Agent12EvaluateResponse]:
        """Executes bounded adaptive retrieval retries when initial evidence fails Agent 12 sufficiency gates."""
        from agents.agent_07_query_transformation_decomposition.interface import Agent07Interface
        from agents.agent_08_dense_retrieval.interface import Agent08Interface
        from agents.agent_09_sparse_retrieval.interface import Agent09Interface
        from agents.agent_10_hybrid_retrieval_fusion.interface import Agent10Interface
        from agents.agent_11_cross_encoder_reranking.interface import Agent11Interface

        t_start = time.perf_counter()
        history: List[RetrievalRoundHistoryItem] = []
        prev_evals: List[Dict[str, Any]] = []

        curr_t = transformation_plan
        curr_8 = agent8_plan
        curr_9 = agent9_plan
        curr_10 = agent10_plan
        curr_11 = agent11_plan

        curr_12 = cls.evaluate_from_upstream(
            validated_query=validated_query,
            routing_plan=routing_plan,
            transformation_plan=curr_t,
            fusion_response=curr_10,
            rerank_response=curr_11,
            db_session=db_session,
            retrieval_round=1,
            retrieval_history=history,
            previous_evaluations=prev_evals,
            elapsed_ms_so_far=(time.perf_counter() - t_start) * 1000.0,
            max_rounds=max_rounds,
        )

        doc_filters = [document_id] if document_id else None

        round_num = 1
        while (
            round_num < max_rounds
            and curr_12.adaptive_action.should_retry
            and curr_12.decision in (EvaluationDecision.ADAPTIVE_RETRIEVE_MORE, EvaluationDecision.REFORMULATE_AND_RETRY)
        ):
            r11_ids = [r.chunk_id for r in list(getattr(curr_11, "results", []) or [])]
            q_hashes = [hash_query_text(getattr(validated_query, "normalized_query", ""))]
            for rq in curr_12.adaptive_action.reformulated_queries:
                q_hashes.append(hash_query_text(rq))

            history.append(
                RetrievalRoundHistoryItem(
                    round_number=round_num,
                    strategy=curr_12.adaptive_action.strategy.value,
                    query_hashes=q_hashes,
                    chunk_ids=r11_ids,
                    coverage_score=curr_12.coverage.weighted_coverage,
                    relevance_score=curr_12.relevance.aggregate_relevance_score,
                    sufficiency_score=curr_12.sufficiency.overall_score,
                    decision=curr_12.decision.value,
                )
            )
            prev_evals.append({"round": round_num, "decision": curr_12.decision.value, "score": curr_12.sufficiency.overall_score})

            round_num += 1
            retry_query_text = (
                curr_12.adaptive_action.reformulated_queries[0]
                if curr_12.adaptive_action.reformulated_queries
                else getattr(validated_query, "normalized_query", "")
            )
            retry_vq = (
                validated_query.model_copy(update={"normalized_query": retry_query_text})
                if hasattr(validated_query, "model_copy")
                else validated_query
            )

            curr_t = Agent07Interface.transform_from_upstream(
                validated_query=retry_vq,
                routing_plan=routing_plan,
                db_session=db_session,
            )
            top_k = curr_12.adaptive_action.suggested_top_k
            curr_8 = Agent08Interface.retrieve_from_upstream(
                validated_query=retry_vq,
                routing_plan=routing_plan,
                transformation_plan=curr_t,
                db_session=db_session,
                top_k=top_k,
                document_filters=doc_filters,
            )
            curr_9 = Agent09Interface.retrieve_from_upstream(
                validated_query=retry_vq,
                routing_plan=routing_plan,
                transformation_plan=curr_t,
                db_session=db_session,
                top_k=top_k,
                exact_match_required=curr_12.adaptive_action.prefer_exact_keyword,
                document_filters=doc_filters,
            )
            curr_10 = Agent10Interface.fuse_from_upstream(
                validated_query=retry_vq,
                routing_plan=routing_plan,
                transformation_plan=curr_t,
                dense_response=curr_8,
                sparse_response=curr_9,
            )
            curr_11 = Agent11Interface.rerank_from_upstream(
                validated_query=retry_vq,
                fusion_response=curr_10,
                routing_plan=routing_plan,
                transformation_plan=curr_t,
            )
            curr_12 = cls.evaluate_from_upstream(
                validated_query=retry_vq,
                routing_plan=routing_plan,
                transformation_plan=curr_t,
                fusion_response=curr_10,
                rerank_response=curr_11,
                db_session=db_session,
                retrieval_round=round_num,
                retrieval_history=history,
                previous_evaluations=prev_evals,
                elapsed_ms_so_far=(time.perf_counter() - t_start) * 1000.0,
                max_rounds=max_rounds,
            )

        return transformation_plan, curr_8, curr_9, curr_10, curr_11, curr_12
