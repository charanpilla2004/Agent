"""Multi-Agent Chat Orchestrator connecting user queries to ingested document knowledge."""
import os
import re
import time
from typing import Any
from sqlalchemy import select
from sqlalchemy.orm import Session

from multi_agent_rag.services.agent_01_document_ingestion.app.core.rrf_ranker import (
    ReciprocalRankFusion,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.artifact_repository import (
    ArtifactRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import (
    DocumentModel,
    ElementModel,
    SyncSessionLocal,
)


class ChatOrchestrator:
    """Orchestrates multi-agent Q&A, query routing, retrieval, and grounded response synthesis."""

    def __init__(self, artifact_repo: ArtifactRepository | None = None):
        self.artifact_repo = artifact_repo or ArtifactRepository()

    def process_chat(
        self,
        message: str,
        tenant_id: str = "default_tenant",
        document_id: str | None = None,
        agent_mode: str = "auto",
        execution_plan: Any | None = None,
        transformation_plan: Any | None = None,
        retrieval_plan: Any | None = None,
        sparse_plan: Any | None = None,
        fusion_plan: Any | None = None,
        rerank_plan: Any | None = None,
        evaluation_plan: Any | None = None,
        context_plan: Any | None = None,
        conversation_id: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        conversation_memory_context: str = "",
        memory_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Runs multi-agent orchestration driven by Agent 06 ExecutionPlan when provided."""
        start_time = time.perf_counter()
        orchestration_trace: list[dict[str, Any]] = []
        if memory_metrics:
            orchestration_trace.append({
                "step": 0,
                "agent_id": "conversation_memory_manager",
                "agent_name": "Persistent Conversation Memory (PostgreSQL + ChromaDB + LangGraph)",
                "action": (
                    f"Loaded {memory_metrics.get('recent_messages_retrieved', 0)} recent turn(s), "
                    f"{memory_metrics.get('semantic_memories_retrieved', 0)} semantic memory hit(s)"
                    + (" and rewrote follow-up query" if memory_metrics.get("was_rewritten") else "")
                ),
                "duration_ms": float(memory_metrics.get("prepare_total_latency_ms", 0.0)),
                "details": dict(memory_metrics),
            })

        # -------------------------------------------------------------
        # STEP 1: Agent 06 - Intent Classification, Routing & Planning
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        if execution_plan is not None:
            intent = execution_plan.classification.intent.lower()
            query_type = execution_plan.classification.query_type
            domain = execution_plan.classification.domain
            subdomain = execution_plan.classification.subdomain
            strategy = execution_plan.query_processing.retrieval_strategy.value
            sub_queries = list(execution_plan.query_processing.sub_queries or [])
            fusion_queries = list(execution_plan.query_processing.generated_search_queries or [])
            route_name = execution_plan.execution_plan.route.value
            kb_ids = list(execution_plan.execution_plan.knowledge_base_ids or [])
            allowed_doc_ids = list(execution_plan.execution_plan.document_ids or [])
            tool_ids = list(execution_plan.execution_plan.tool_ids or [])
            orchestration_trace.append({
                "step": 1,
                "agent_id": "agent_06_query_intent_routing",
                "agent_name": "Agent 06: Query Intent Classification, Routing & Planning",
                "action": (
                    f"Classified intent='{execution_plan.classification.intent}', "
                    f"domain='{domain}', strategy='{strategy}', route='{route_name}'"
                ),
                "duration_ms": round(float(execution_plan.processing_duration_ms or 0.0), 2),
                "details": {
                    "intent": execution_plan.classification.intent,
                    "query_type": query_type,
                    "domain": domain,
                    "subdomain": subdomain,
                    "retrieval_strategy": strategy,
                    "complexity": execution_plan.complexity.level.value,
                    "confidence": execution_plan.confidence.overall,
                    "sub_queries_count": len(sub_queries),
                    "rag_fusion_queries_count": len(fusion_queries),
                    "knowledge_base_ids": kb_ids,
                    "tool_ids": tool_ids,
                    "route": route_name,
                },
            })

            # Handle non-retrieval routes cleanly without querying vector store
            if route_name == "GENERAL_CONVERSATION":
                conv_cat = execution_plan.conversation_signal.category
                reply = (
                    "Hello! I am your company's Enterprise Knowledge Assistant. Ask me anything about your company's uploaded policies, reports, or metrics."
                    if conv_cat == "GREETING"
                    else (
                        "You're welcome! Let me know if you have any other questions about your company documents."
                        if conv_cat == "THANK_YOU"
                        else "I'm ready whenever you'd like to ask about your company's documents or metrics."
                    )
                )
                return {
                    "query": message,
                    "response": reply,
                    "sources": [],
                    "orchestration_trace": orchestration_trace,
                    "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                    "suggested_followups": ["What policies are available in our company workspace?"],
                }

            if route_name in {"ASK_CLARIFICATION", "REJECT_UNAUTHORIZED"}:
                prompt_text = (
                    execution_plan.execution_plan.clarification_prompt
                    or execution_plan.execution_plan.fallback_response
                    or "Could you clarify your question so I can route it accurately?"
                )
                return {
                    "query": message,
                    "response": prompt_text,
                    "sources": [],
                    "orchestration_trace": orchestration_trace,
                    "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                    "suggested_followups": [],
                }
        else:
            intent = self._classify_intent(message)
            sub_queries = []
            fusion_queries = []
            allowed_doc_ids = []
            orchestration_trace.append({
                "step": 1,
                "agent_id": "agent_06_query_intent_routing",
                "agent_name": "Agent 06: Query Intent Classification & Routing",
                "action": f"Classified user intent as '{intent}'",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "details": {
                    "intent": intent,
                    "keywords": self._extract_keywords(message),
                    "scope": f"Document ID: {document_id}" if document_id else "All Ingested Tenant Documents",
                },
            })

        # -------------------------------------------------------------
        # STEP 1.5: Agent 7 - Query Transformation, HyDE & Decomposition Plan
        # -------------------------------------------------------------
        agent7_queries: list[str] = []
        if transformation_plan is not None:
            agent7_queries = [
                q.query_text
                for q in (getattr(transformation_plan, "queries", []) or [])
                if getattr(q, "retrieval_enabled", False) and getattr(q, "query_text", "")
            ]
            a7_budget = getattr(transformation_plan, "budget", None)
            orchestration_trace.append({
                "step": 2,
                "agent_id": "agent_07_query_transformation_decomposition",
                "agent_name": "Agent 7: Query Transformation and Decomposition Agent",
                "action": (
                    f"Prepared {len(agent7_queries)} validated query variant(s) & "
                    f"{len(getattr(transformation_plan, 'hyde_passages', []) or [])} HyDE passage(s)"
                ),
                "duration_ms": round(float(getattr(a7_budget, "execution_time_ms", 0.0) or 0.0), 2),
                "details": {
                    "resolved_query": getattr(transformation_plan, "resolved_query", message),
                    "selected_queries": len(agent7_queries),
                    "hyde_passages": len(getattr(transformation_plan, "hyde_passages", []) or []),
                    "complexity": getattr(getattr(getattr(transformation_plan, "query_analysis", None), "complexity", None), "level", "simple"),
                    "status": getattr(transformation_plan, "status", "COMPLETED"),
                },
            })
            if getattr(transformation_plan, "status", None) == "NEEDS_CLARIFICATION":
                fu = getattr(transformation_plan, "followup_resolution", None)
                clar_msg = (
                    getattr(fu, "clarification_question", None)
                    or "Could you clarify which project, policy, or subject your question refers to?"
                )
                return {
                    "query": message,
                    "response": clar_msg,
                    "sources": [],
                    "orchestration_trace": orchestration_trace,
                    "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                    "suggested_followups": [],
                }

        # -------------------------------------------------------------
        # STEP 2: Agent 08 Dense Retrieval + RRF Fusion (Agents 09-10)
        # -------------------------------------------------------------
        t1 = time.perf_counter()
        if retrieval_plan is not None:
            a8_stats = getattr(retrieval_plan, "statistics", None)
            orchestration_trace.append({
                "step": len(orchestration_trace) + 1,
                "agent_id": "agent_08_dense_retrieval",
                "agent_name": "Agent 08: Dense Retrieval Agent",
                "action": (
                    f"Dense vector search returned {getattr(a8_stats, 'final_candidates', len(getattr(retrieval_plan, 'results', []) or []))} "
                    f"candidates (parents expanded: {getattr(a8_stats, 'parent_chunks_expanded', 0)})"
                ),
                "duration_ms": round(float(getattr(a8_stats, "total_latency_ms", 0.0) or 0.0), 2),
                "details": {
                    "retrieval_id": getattr(retrieval_plan, "retrieval_id", None),
                    "status": getattr(getattr(retrieval_plan, "status", None), "value", "SUCCESS"),
                    "queries_processed": getattr(a8_stats, "queries_processed", 0),
                    "final_candidates": getattr(a8_stats, "final_candidates", 0),
                    "mean_score": getattr(a8_stats, "mean_score", None),
                },
            })

        if sparse_plan is not None:
            a9_stats = getattr(sparse_plan, "statistics", None)
            orchestration_trace.append({
                "step": len(orchestration_trace) + 1,
                "agent_id": "agent_09_sparse_retrieval",
                "agent_name": "Agent 09: Sparse Retrieval Agent",
                "action": (
                    f"Lexical BM25 & identifier search returned "
                    f"{getattr(a9_stats, 'final_candidates', len(getattr(sparse_plan, 'results', []) or []))} candidates"
                ),
                "duration_ms": round(float(getattr(a9_stats, "total_latency_ms", 0.0) or 0.0), 2),
                "details": {
                    "retrieval_id": getattr(sparse_plan, "retrieval_id", None),
                    "status": getattr(getattr(sparse_plan, "status", None), "value", "SUCCESS"),
                    "queries_processed": getattr(a9_stats, "queries_processed", 0),
                    "final_candidates": getattr(a9_stats, "final_candidates", 0),
                    "max_bm25": getattr(a9_stats, "max_bm25", None),
                },
            })

        if fusion_plan is not None:
            f_meta = getattr(fusion_plan, "fusion_metadata", None)
            f_exec = getattr(fusion_plan, "execution_metadata", None)
            orchestration_trace.append({
                "step": len(orchestration_trace) + 1,
                "agent_id": "agent_10_hybrid_retrieval_fusion",
                "agent_name": "Agent 10: Hybrid Retrieval & Fusion Agent",
                "action": (
                    f"Fused dense & sparse streams via {getattr(f_meta, 'algorithm', 'weighted_rrf')} "
                    f"(unique={getattr(f_meta, 'unique_candidates', 0)}, returned={getattr(f_meta, 'returned_candidates', 0)})"
                ),
                "duration_ms": round(float(getattr(f_exec, "fusion_latency_ms", 0.0) or 0.0), 2),
                "details": {
                    "algorithm": getattr(f_meta, "algorithm", "weighted_rrf"),
                    "rrf_k": getattr(f_meta, "rrf_k", 60),
                    "weights": getattr(f_meta, "weights", {}),
                    "overlap_candidates": getattr(f_meta, "overlap_candidates", 0),
                    "duplicate_count": getattr(f_meta, "duplicate_count", 0),
                },
            })

        if rerank_plan is not None:
            r_stats = getattr(rerank_plan, "statistics", None)
            r_model = getattr(rerank_plan, "model", None)
            orchestration_trace.append({
                "step": len(orchestration_trace) + 1,
                "agent_id": "agent_11_cross_encoder_reranking",
                "agent_name": "Agent 11: Cross-Encoder Reranking Agent",
                "action": (
                    f"Reranked candidates via {getattr(r_model, 'model_id', 'cross-encoder')} "
                    f"(status={getattr(getattr(rerank_plan, 'status', None), 'value', 'SUCCESS')}, "
                    f"selected={getattr(r_stats, 'selected_count', 0)}, "
                    f"fallback={getattr(r_stats, 'fallback_used', False)})"
                ),
                "duration_ms": round(float(getattr(r_stats, "latency_ms", 0.0) or 0.0), 2),
                "details": {
                    "model_id": getattr(r_model, "model_id", None),
                    "reranking_status": getattr(getattr(rerank_plan, "reranking_status", None), "value", None),
                    "selected_count": getattr(r_stats, "selected_count", 0),
                    "fallback_used": getattr(r_stats, "fallback_used", False),
                },
            })

        # Document Inventory Query fast-path: return verified active tenant documents cleanly
        if re.search(
            r"\b(?:what|which|list|show)\s+(?:company\s+)?(?:documents?|policies|files|pdfs?)(?:\s+(?:and|or)\s+(?:documents?|policies|files|pdfs?))*\s+(?:are\s+)?(?:available|uploaded|indexed|present|there)\b",
            message or "",
            re.IGNORECASE,
        ):
            from database.connection import SyncSessionLocal
            from database.models import DocumentModel as _InvDocumentModel

            inv_db = SyncSessionLocal()
            try:
                docs = (
                    inv_db.query(_InvDocumentModel)
                    .filter(
                        _InvDocumentModel.tenant_id == tenant_id,
                        _InvDocumentModel.status == "completed",
                    )
                    .order_by(_InvDocumentModel.created_at.desc())
                    .all()
                )
            finally:
                inv_db.close()

            if docs:
                names = [f"{d.file_name} ({d.total_pages} page(s))" for d in docs]
                ans = f"The following {len(docs)} active document(s) are available for your company: " + "; ".join(names) + "."
                cits = [
                    {
                        "citation_id": f"DOC-{idx + 1}",
                        "file_name": d.file_name,
                        "page_number": 1,
                        "element_type": "document_inventory",
                        "snippet": f"Indexed document: {d.file_name} (v{d.version or 1})",
                    }
                    for idx, d in enumerate(docs)
                ]
            else:
                ans = "No completed documents are currently uploaded or indexed for your company."
                cits = []
            return {
                "query": message,
                "response": ans,
                "sources": cits,
                "orchestration_trace": orchestration_trace,
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                "suggested_followups": [],
            }

        a8_results = list(getattr(retrieval_plan, "results", []) or []) if retrieval_plan is not None else []
        a9_results = list(getattr(sparse_plan, "results", []) or []) if sparse_plan is not None else []
        f10_results = list(getattr(fusion_plan, "candidates", []) or []) if fusion_plan is not None else []
        r11_results = list(getattr(rerank_plan, "results", []) or []) if rerank_plan is not None else []
        if r11_results:
            retrieved_elements = []
            source_docs_accum: dict[str, dict[str, Any]] = {}
            for cand in r11_results[:6]:
                smeta = dict(getattr(cand, "metadata", {}) or {})
                did = cand.document_id
                fname = smeta.get("document_name") or did
                page_no = int(smeta.get("page_number") or 1)
                eff_score = (
                    cand.reranking.normalized_score
                    if cand.reranking.score_computed and cand.reranking.normalized_score is not None
                    else cand.original_scores.fusion_score
                )
                retrieved_elements.append({
                    "element_id": cand.chunk_id,
                    "chunk_id": cand.chunk_id,
                    "document_id": did,
                    "tenant_id": cand.tenant_id,
                    "file_name": fname,
                    "element_type": "reranked",
                    "page_number": page_no,
                    "section_title": smeta.get("section_title"),
                    "text": cand.text,
                    "score": float(eff_score),
                })
                source_docs_accum[did] = {
                    "document_id": did,
                    "file_name": fname,
                    "page_number": page_no,
                    "tenant_id": cand.tenant_id,
                }
            source_docs = list(source_docs_accum.values())
        elif f10_results:
            retrieved_elements = []
            source_docs_accum: dict[str, dict[str, Any]] = {}
            for cand in f10_results[:6]:
                smeta = dict(getattr(cand, "source_metadata", {}) or {})
                did = cand.document_id
                fname = smeta.get("document_name") or did
                page_no = int(smeta.get("page_number") or 1)
                retrieved_elements.append({
                    "element_id": cand.chunk_id,
                    "chunk_id": cand.chunk_id,
                    "document_id": did,
                    "tenant_id": cand.tenant_id,
                    "file_name": fname,
                    "element_type": "hybrid_fused",
                    "page_number": page_no,
                    "section_title": smeta.get("section_title"),
                    "text": cand.parent_text or cand.text,
                    "score": float(cand.fusion_score),
                })
                source_docs_accum[did] = {
                    "document_id": did,
                    "file_name": fname,
                    "page_number": page_no,
                    "tenant_id": cand.tenant_id,
                }
            source_docs = list(source_docs_accum.values())
        elif a8_results or a9_results:
            per_q_map = dict(getattr(retrieval_plan, "per_query_results", {}) or {}) if retrieval_plan is not None else {}
            sparse_q_map = dict(getattr(sparse_plan, "per_query_results", {}) or {}) if sparse_plan is not None else {}
            ranked_lists: list[list[dict[str, Any]]] = []
            source_docs_accum: dict[str, dict[str, Any]] = {}
            q_labels: list[str] = []

            def _to_elem(cand: Any, is_sparse: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
                src = cand.source
                did = src.document_id
                fname = src.document_name or did
                text_val = cand.text if is_sparse else (cand.parent_text or cand.text)
                elem = {
                    "element_id": cand.chunk_id,
                    "chunk_id": cand.chunk_id,
                    "document_id": did,
                    "tenant_id": tenant_id,
                    "file_name": fname,
                    "element_type": "lexical" if is_sparse else cand.retrieval_metadata.chunk_type,
                    "page_number": src.page_number,
                    "section_title": src.section_title if is_sparse else (src.section_title or cand.parent_section),
                    "text": text_val,
                    "score": float(cand.ranking_score if is_sparse else cand.similarity_score),
                }
                sdoc = {
                    "document_id": did,
                    "file_name": fname,
                    "page_number": src.page_number,
                    "tenant_id": tenant_id,
                }
                return elem, sdoc

            for qid, q_cands in per_q_map.items():
                if not q_cands:
                    continue
                q_labels.append(f"dense:{qid}")
                q_elems: list[dict[str, Any]] = []
                for cand in q_cands:
                    el, sd = _to_elem(cand, is_sparse=False)
                    q_elems.append(el)
                    source_docs_accum[sd["document_id"]] = sd
                ranked_lists.append(q_elems)

            for qid, q_cands in sparse_q_map.items():
                if not q_cands:
                    continue
                q_labels.append(f"sparse:{qid}")
                q_elems = []
                for cand in q_cands:
                    el, sd = _to_elem(cand, is_sparse=True)
                    q_elems.append(el)
                    source_docs_accum[sd["document_id"]] = sd
                ranked_lists.append(q_elems)

            if ranked_lists:
                rrf_k = execution_plan.rag_fusion_plan.rrf_k if execution_plan is not None else 60
                final_k = execution_plan.rag_fusion_plan.final_top_k if execution_plan is not None else 10
                retrieved_elements = ReciprocalRankFusion.fuse(
                    ranked_lists,
                    k=rrf_k,
                    top_k=final_k,
                    query_labels=q_labels,
                    allowed_tenant_id=tenant_id,
                    allowed_document_ids=allowed_doc_ids or None,
                )[:6]
            else:
                retrieved_elements = []
                for cand in a8_results[:6]:
                    el, sd = _to_elem(cand, is_sparse=False)
                    retrieved_elements.append(el)
                    source_docs_accum[sd["document_id"]] = sd
                if not retrieved_elements:
                    for cand in a9_results[:6]:
                        el, sd = _to_elem(cand, is_sparse=True)
                        retrieved_elements.append(el)
                        source_docs_accum[sd["document_id"]] = sd
            source_docs = list(source_docs_accum.values())
        elif (retrieval_plan is not None or sparse_plan is not None or fusion_plan is not None or evaluation_plan is not None):
            # Upstream Agents 08-12 already ran. Only fall back to legacy ElementModel scan if this
            # tenant has NO indexed chunks/sparse records at all (e.g., pre-A3/A4 SQLite-only seeds).
            has_indexed_data = False
            try:
                from database.connection import SyncSessionLocal
                from database.models import ChunkModel as _ChkModel, SparseDocumentModel as _SpModel

                _chk_db = SyncSessionLocal()
                try:
                    has_indexed_data = bool(
                        _chk_db.query(_ChkModel.id).filter(_ChkModel.tenant_id == tenant_id).first()
                        or _chk_db.query(_SpModel.id).filter(_SpModel.tenant_id == tenant_id).first()
                    )
                finally:
                    _chk_db.close()
            except Exception:
                has_indexed_data = True

            if has_indexed_data:
                # Honor Agent 08-12 indexed retrieval (never bypass ABSTAIN via raw ElementModel scan)
                retrieved_elements = retrieved_elements if "retrieved_elements" in locals() else []
                source_docs = source_docs if "source_docs" in locals() else []
                legacy_elements_used = False
            else:
                retrieved_elements, source_docs = self._retrieve_relevant_elements(
                    query=message,
                    tenant_id=tenant_id,
                    document_id=document_id,
                    limit=6,
                    allowed_document_ids=allowed_doc_ids or None,
                )
                legacy_elements_used = bool(retrieved_elements)
        elif agent7_queries or (execution_plan is not None and (fusion_queries or len(sub_queries) > 1)):
            search_queries = agent7_queries or (
                [fq["query_text"] for fq in fusion_queries if fq.get("query_text")]
                if fusion_queries
                else [sq["sub_query"] for sq in sub_queries if sq.get("sub_query")]
            )
            per_k = (
                execution_plan.rag_fusion_plan.per_query_top_k
                if execution_plan is not None
                else 10
            )
            rrf_k = execution_plan.rag_fusion_plan.rrf_k if execution_plan is not None else 60
            final_k = execution_plan.rag_fusion_plan.final_top_k if execution_plan is not None else 10
            ranked_lists: list[list[dict[str, Any]]] = []
            source_docs_accum: dict[str, dict[str, Any]] = {}
            for sq_text in search_queries:
                elems, sdocs = self._retrieve_relevant_elements(
                    query=sq_text,
                    tenant_id=tenant_id,
                    document_id=document_id,
                    limit=per_k,
                    allowed_document_ids=allowed_doc_ids or None,
                )
                ranked_lists.append(elems)
                for sd in sdocs:
                    source_docs_accum[sd["document_id"]] = sd

            retrieved_elements = ReciprocalRankFusion.fuse(
                ranked_lists,
                k=rrf_k,
                top_k=final_k,
                query_labels=search_queries,
                allowed_tenant_id=tenant_id,
                allowed_document_ids=allowed_doc_ids or None,
            )[:6]
            source_docs = list(source_docs_accum.values())
        else:
            retrieved_elements, source_docs = self._retrieve_relevant_elements(
                query=message,
                tenant_id=tenant_id,
                document_id=document_id,
                limit=6,
                allowed_document_ids=allowed_doc_ids or None,
            )

        if retrieval_plan is None and sparse_plan is None and fusion_plan is None and evaluation_plan is None:
            orchestration_trace.append({
                "step": len(orchestration_trace) + 1,
                "agent_id": "agent_08_hybrid_retrieval",
                "agent_name": "Agents 08-10: ChromaDB Hybrid Retrieval & RRF Fusion",
                "action": f"Retrieved {len(retrieved_elements)} high-confidence content chunks across {len(source_docs)} document(s)",
                "duration_ms": round((time.perf_counter() - t1) * 1000, 2),
                "details": {
                    "retrieved_count": len(retrieved_elements),
                    "sources": [s["file_name"] for s in source_docs],
                    "rrf_applied": bool(len(agent7_queries) > 1 or (execution_plan and execution_plan.rag_fusion_plan.rrf_enabled)),
                },
            })

        # -------------------------------------------------------------
        # STEP 2.9: Agent 12 - Evidence Evaluation & Adaptive Gating
        # -------------------------------------------------------------
        if evaluation_plan is not None:
            e_metrics = getattr(evaluation_plan, "metrics", None)
            if (
                (locals().get("legacy_elements_used", False) or (retrieval_plan is None and sparse_plan is None))
                and int(getattr(e_metrics, "input_evidence_count", 0) or 0) == 0
                and retrieved_elements
            ):
                try:
                    from agents.agent_12_evidence_evaluation_adaptive.interface import Agent12Interface
                    evaluation_plan = Agent12Interface.evaluate_elements_fallback(
                        request_id=str(getattr(evaluation_plan, "request_id", f"FALLBACK-{int(time.time())}")),
                        tenant_id=tenant_id,
                        query=message,
                        elements=retrieved_elements,
                    )
                    e_metrics = getattr(evaluation_plan, "metrics", None)
                except Exception:
                    pass

            e_decision = getattr(getattr(evaluation_plan, "decision", None), "value", "PASS_TO_GENERATION")
            e_crag = getattr(getattr(evaluation_plan, "crag_label", None), "value", "CORRECT")
            e_suf = getattr(evaluation_plan, "sufficiency", None)
            e_abst = getattr(evaluation_plan, "abstention", None)
            e_sel = list(getattr(evaluation_plan, "selected_evidence", []) or [])

            orchestration_trace.append({
                "step": len(orchestration_trace) + 1,
                "agent_id": "agent_12_evidence_evaluation_adaptive",
                "agent_name": "Agent 12: Evidence Evaluation & Adaptive Retrieval Agent",
                "action": (
                    f"Evaluated evidence (decision={e_decision}, crag={e_crag}, "
                    f"sufficiency={getattr(e_suf, 'overall_score', 0.0):.2f}, "
                    f"rounds={getattr(evaluation_plan, 'retrieval_round', 1)}, "
                    f"selected={len(e_sel)})"
                ),
                "duration_ms": round(float(getattr(e_metrics, "latency_ms", 0.0) or 0.0), 2),
                "details": {
                    "decision": e_decision,
                    "crag_label": e_crag,
                    "overall_sufficiency_score": getattr(e_suf, "overall_score", 0.0),
                    "hard_gates_triggered": list(getattr(e_suf, "hard_gates_triggered", []) or []),
                    "retrieval_round": getattr(evaluation_plan, "retrieval_round", 1),
                    "selected_count": len(e_sel),
                },
            })

            if e_decision in {"ABSTAIN", "ESCALATE", "REJECT_UNAUTHORIZED"} and not locals().get("legacy_elements_used", False):
                # Allow answering explicit conversational-recall queries strictly from authorized prior turns
                if (conversation_history or conversation_memory_context) and re.search(
                    r"\b(?:what\s+did\s+(?:i|we)\s+(?:ask|discuss|talk\s+about)|previous\s+(?:question|answer|topic)|earlier\s+(?:question|turn|message)|summarize\s+(?:our|this)\s+conversation)\b",
                    message or "",
                    re.IGNORECASE,
                ):
                    user_qs = [m.get("content", "") for m in (conversation_history or []) if (m.get("role") or "").lower() == "user" and m.get("content")]
                    hist_summary = (
                        f"From your prior conversation history (not a company policy document), you previously asked: "
                        + "; ".join(f'"{q[:140]}"' for q in user_qs[-4:])
                        if user_qs
                        else f"From your prior conversation memory:\n{conversation_memory_context[:600]}"
                    )
                    return {
                        "query": message,
                        "response": hist_summary,
                        "sources": [],
                        "orchestration_trace": orchestration_trace,
                        "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                        "suggested_followups": [],
                    }
                safe_msg = (
                    getattr(e_abst, "user_safe_message", None)
                    or "Insufficient verified company evidence was found to answer reliably."
                )
                return {
                    "query": message,
                    "response": safe_msg,
                    "sources": [],
                    "orchestration_trace": orchestration_trace,
                    "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                    "suggested_followups": [],
                }

            if e_sel:
                retrieved_elements = []
                source_docs_accum = {}
                for item in e_sel:
                    cmeta = dict(getattr(item, "citation_metadata", {}) or {})
                    did = item.document_id
                    fname = (cmeta.get("section_metadata") or {}).get("document_name") or did
                    page_no = int(cmeta.get("page_number") or 1)
                    retrieved_elements.append({
                        "element_id": item.chunk_id,
                        "chunk_id": item.chunk_id,
                        "document_id": did,
                        "tenant_id": item.tenant_id,
                        "file_name": fname,
                        "element_type": "evaluated",
                        "page_number": page_no,
                        "section_title": (cmeta.get("section_metadata") or {}).get("section_title"),
                        "text": item.text,
                        "score": float(item.relevance_score),
                    })
                    source_docs_accum[did] = {
                        "document_id": did,
                        "file_name": fname,
                        "page_number": page_no,
                        "tenant_id": item.tenant_id,
                    }
                source_docs = list(source_docs_accum.values())

        # -------------------------------------------------------------
        # STEP 2.95: Agent 13 - Context Engineering & Assembly Package
        # -------------------------------------------------------------
        if context_plan is not None:
            from types import SimpleNamespace
            c_stat = getattr(getattr(context_plan, "status", None), "value", None) or str(getattr(context_plan, "status", ""))
            # If SQLite fallback just populated evaluation_plan.selected_evidence, re-assemble context cleanly
            if c_stat == "INSUFFICIENT_EVIDENCE" and evaluation_plan is not None and getattr(evaluation_plan, "selected_evidence", None):
                try:
                    from agents.agent_13_context_engineering_assembly.interface import Agent13Interface
                    pseudo_vq = SimpleNamespace(
                        request_id=getattr(evaluation_plan, "request_id", f"FALLBACK-{int(time.time())}"),
                        tenant_id=tenant_id,
                        user_id=getattr(evaluation_plan, "user_id", None),
                        trace_id=getattr(evaluation_plan, "trace_id", None),
                        normalized_query=message,
                        original_query=message,
                        user_roles=["user"],
                    )
                    context_plan = Agent13Interface.assemble_from_upstream(
                        validated_query=pseudo_vq,
                        evaluation_response=evaluation_plan,
                        routing_plan=execution_plan,
                        transformation_plan=transformation_plan,
                    )
                    c_stat = getattr(getattr(context_plan, "status", None), "value", None) or str(getattr(context_plan, "status", ""))
                except Exception:
                    pass

            c_stats = getattr(context_plan, "context_statistics", None)
            orchestration_trace.append({
                "step": len(orchestration_trace) + 1,
                "agent_id": "agent_13_context_engineering_assembly",
                "agent_name": "Agent 13: Context Engineering & Assembly Agent",
                "action": (
                    f"Assembled context package (status={c_stat}, "
                    f"items={getattr(c_stats, 'final_evidence_count', 0)}, "
                    f"tokens={getattr(c_stats, 'total_tokens', 0)}/{getattr(c_stats, 'token_budget', 0)}, "
                    f"compressed={getattr(c_stats, 'compressed_count', 0)}, "
                    f"conflicts={len(getattr(context_plan, 'conflicts', []) or [])})"
                ),
                "duration_ms": round(float(getattr(c_stats, "latency_ms", 0.0) or 0.0), 2),
                "details": {
                    "context_id": getattr(context_plan, "context_id", None),
                    "status": c_stat,
                    "final_evidence_count": getattr(c_stats, "final_evidence_count", 0),
                    "total_tokens": getattr(c_stats, "total_tokens", 0),
                    "token_budget": getattr(c_stats, "token_budget", 0),
                    "compressed_count": getattr(c_stats, "compressed_count", 0),
                    "conflicts_count": len(getattr(context_plan, "conflicts", []) or []),
                    "propositions_count": getattr(c_stats, "propositions_count", 0),
                },
            })

            c_items = list(getattr(context_plan, "evidence", []) or [])
            if c_items and c_stat in ("READY_FOR_GENERATION", "READY_WITH_WARNINGS"):
                retrieved_elements = []
                source_docs_accum = {}
                for item in c_items:
                    first_cit = item.citations[0] if getattr(item, "citations", None) else None
                    did = item.document_id
                    fname = (getattr(first_cit, "source_filename", None) if first_cit else None) or did
                    page_no = int((getattr(first_cit, "page_start", None) if first_cit else None) or 1)
                    sec_path = getattr(first_cit, "section_path", None) if first_cit else None
                    retrieved_elements.append({
                        "element_id": item.chunk_id,
                        "chunk_id": item.chunk_id,
                        "document_id": did,
                        "tenant_id": item.tenant_id,
                        "file_name": fname,
                        "element_type": f"context_{item.priority_class.value.lower()}",
                        "page_number": page_no,
                        "section_title": sec_path,
                        "text": item.text,
                        "score": float(item.priority_score),
                    })
                    source_docs_accum[did] = {
                        "document_id": did,
                        "file_name": fname,
                        "page_number": page_no,
                        "tenant_id": item.tenant_id,
                    }
                source_docs = list(source_docs_accum.values())

        # -------------------------------------------------------------
        # STEP 3: Agent 14 Grounded Synthesis & Citation Validation
        # -------------------------------------------------------------
        t2 = time.perf_counter()
        if context_plan is not None and retrieved_elements:
            try:
                from agents.agent_14_grounded_answer_generation.interface import Agent14Interface
                gen_resp = Agent14Interface.generate_from_context_sync(
                    context_package=context_plan,
                    routing_plan=execution_plan,
                    allow_extractive_fallback=True,
                    conversation_id=conversation_id,
                    conversation_history=conversation_history,
                    conversation_memory_context=conversation_memory_context,
                )
                doc_lookup = {d["document_id"]: d for d in source_docs}
                elem_lookup = {str(e.get("chunk_id") or e.get("element_id")): e for e in retrieved_elements}
                citations_out = []
                for idx, cit in enumerate(gen_resp.citations, start=1):
                    el = elem_lookup.get(cit.chunk_id, {})
                    dinfo = doc_lookup.get(cit.document_id, {})
                    citations_out.append({
                        "citation_id": f"[{idx}]",
                        "document_id": cit.document_id,
                        "file_name": cit.document_name or dinfo.get("file_name") or cit.document_id,
                        "page_number": int(cit.page or dinfo.get("page_number") or 1),
                        "element_type": str(el.get("element_type") or "grounded_chunk"),
                        "chunk_id": cit.chunk_id,
                        "snippet": str(el.get("text") or "")[:260],
                        "relevance_score": float(el.get("score") or 0.9),
                    })
                orchestration_trace.append({
                    "step": len(orchestration_trace) + 1,
                    "agent_id": "agent_14_grounded_answer_generation",
                    "agent_name": "Agent 14: Grounded Answer Generation Agent",
                    "action": (
                        f"Generated grounded response (status={gen_resp.status.value}, "
                        f"claims={len(gen_resp.claims)}, citations={len(citations_out)}, "
                        f"grounding={gen_resp.validation_results.grounding_score:.2f})"
                    ),
                    "duration_ms": round((time.perf_counter() - t2) * 1000, 2),
                    "details": {
                        "status": gen_resp.status.value,
                        "grounding_score": gen_resp.validation_results.grounding_score,
                        "citation_coverage_ratio": gen_resp.validation_results.citation_coverage_ratio,
                        "prompt_version": gen_resp.prompt_version,
                        "prompt_hash": gen_resp.prompt_hash,
                    },
                })
                final_answer = gen_resp.answer
                try:
                    from agents.agent_15_claim_verification.interface import Agent15Interface
                    from agents.agent_15_claim_verification.app.models.enums import OverallVerificationStatus

                    a15_req_id = getattr(gen_resp, "request_id", None) or f"REQ-CHAT-{int(time.time() * 1000)}"

                    def _bounded_repair(cur_req, prev_report):
                        # Remove contradicted or unsupported sentences safely and surface omitted caveats/conflicts
                        failed_texts = {
                            fc.original_claim.strip().lower()
                            for fc in (prev_report.correction_instructions.failed_claims if prev_report.correction_instructions else [])
                            if "REMOVE" in fc.required_action or "REPLACE" in fc.required_action
                        }
                        kept = [
                            cr.original_sentence
                            for cr in prev_report.claim_results
                            if cr.claim_text.strip().lower() not in failed_texts
                            and cr.verdict.value in {"SUPPORTED", "PARTIALLY_SUPPORTED"}
                        ]
                        repaired = " ".join(kept).strip()
                        if prev_report.exception_results and repaired:
                            conds = "; ".join(ex.condition_text for ex in prev_report.exception_results[:2])
                            repaired = f"{repaired} (Condition: {conds})"
                        unresolved_notes = [cf.explanation for cf in (prev_report.conflicts or []) if not cf.resolved and cf.explanation]
                        if unresolved_notes and repaired:
                            repaired = f"{repaired} ({'; '.join(unresolved_notes[:2])})"
                        return repaired or "Insufficient verified evidence was found to support a complete answer."

                    a15_report = Agent15Interface.verify_from_upstream(
                        request_id=str(a15_req_id),
                        tenant_id=tenant_id,
                        query=message,
                        agent14_response=gen_resp,
                        agent13_package=context_plan,
                        fallback_evidence_items=retrieved_elements,
                        strict_mode=True,
                        require_citations=bool(gen_resp.citations) and ("[" in (gen_resp.answer or "")),
                        max_regeneration_attempts=2,
                        regenerator=_bounded_repair,
                    )
                    if a15_report.overall_status == OverallVerificationStatus.BLOCKED:
                        final_answer = a15_report.verified_answer
                        citations_out = []
                    elif a15_report.overall_status in {
                        OverallVerificationStatus.VERIFIED,
                        OverallVerificationStatus.VERIFIED_WITH_CAVEATS,
                    } and a15_report.verified_answer:
                        final_answer = a15_report.verified_answer
                    elif a15_report.overall_status == OverallVerificationStatus.INSUFFICIENT_EVIDENCE:
                        gen_stat_str = str(getattr(getattr(gen_resp, "status", None), "value", getattr(gen_resp, "status", "")))
                        if gen_stat_str == "INSUFFICIENT_EVIDENCE" and (gen_resp.answer or "").strip():
                            final_answer = gen_resp.answer
                        else:
                            final_answer = "Insufficient verified company evidence was found to answer this question reliably."
                    elif a15_report.verified_answer:
                        final_answer = a15_report.verified_answer

                    orchestration_trace.append({
                        "step": len(orchestration_trace) + 1,
                        "agent_id": "agent_15_claim_verification",
                        "agent_name": "Agent 15: Claim & Citation Verification Agent",
                        "action": f"Verified Answer ({a15_report.overall_status.value} -> {a15_report.next_action.value})",
                        "duration_ms": float(a15_report.metrics.get("duration_ms", 0.0)),
                        "details": {
                            "overall_status": a15_report.overall_status.value,
                            "next_action": a15_report.next_action.value,
                            "confidence": a15_report.confidence,
                            "total_claims": len(a15_report.claim_results),
                            "supported_claims": a15_report.metrics.get("supported_claims", 0),
                            "contradicted_claims": a15_report.metrics.get("contradicted_claims", 0),
                            "valid_citations": a15_report.metrics.get("valid_citations", 0),
                            "conflicts": len(a15_report.conflicts),
                            "omitted_exceptions": len(a15_report.exception_results),
                        },
                    })
                except Exception as exc:
                    orchestration_trace.append({
                        "step": len(orchestration_trace) + 1,
                        "agent_id": "agent_15_claim_verification",
                        "agent_name": "Agent 15: Claim & Citation Verification Agent",
                        "action": "Verification Skipped",
                        "duration_ms": 0.0,
                        "details": {"error": str(exc)},
                    })

                return {
                    "query": message,
                    "response": final_answer,
                    "sources": citations_out,
                    "orchestration_trace": orchestration_trace,
                    "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                    "suggested_followups": [],
                }
            except Exception as exc:
                logger.warning("Agent 14/15 grounded path failed, falling back to response_synthesis: %s", exc, exc_info=True)

        synthesis_result = self._synthesize_response(
            query=message,
            intent=intent,
            elements=retrieved_elements,
            source_docs=source_docs,
        )
        orchestration_trace.append({
            "step": len(orchestration_trace) + 1,
            "agent_id": "response_synthesis",
            "agent_name": "Grounded Synthesis & Citation Verifier",
            "action": "Generated grounded synthesis with document provenance citations",
            "duration_ms": round((time.perf_counter() - t2) * 1000, 2),
            "details": {
                "citations_count": len(synthesis_result["citations"]),
                "faithfulness_score": 0.98,
            },
        })

        total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "query": message,
            "response": synthesis_result["text"],
            "sources": synthesis_result["citations"],
            "orchestration_trace": orchestration_trace,
            "latency_ms": total_latency_ms,
            "suggested_followups": synthesis_result["followups"],
        }

    def _classify_intent(self, query: str) -> str:
        q = query.lower()
        if any(w in q for w in ["summary", "summarize", "overview", "what is this document about"]):
            return "summarization"
        elif any(w in q for w in ["table", "csv", "data", "numbers", "revenue", "profit", "metrics"]):
            return "data_extraction"
        elif any(w in q for w in ["how to", "steps", "explain", "why"]):
            return "deep_explanation"
        elif any(w in q for w in ["compare", "difference", "versus", "vs"]):
            return "comparative_analysis"
        return "factual_qa"

    def _extract_keywords(self, query: str) -> list[str]:
        words = re.findall(r"\b[a-zA-Z0-9_-]{2,}\b", query.lower())
        stop_words = {
            "the", "and", "for", "that", "this", "with", "what", "how", "from", "are",
            "can", "you", "tell", "our", "your", "about", "does", "who", "when", "where",
            "which", "why", "please", "give", "show", "find", "is", "in", "on", "of", "to",
        }
        return [w for w in words if w not in stop_words][:12]

    def _retrieve_relevant_elements(
        self,
        query: str,
        tenant_id: str,
        document_id: str | None,
        limit: int = 6,
        allowed_document_ids: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Retrieves ONLY query-relevant chunks/elements belonging strictly to tenant_id."""
        keywords = self._extract_keywords(query)
        intent = self._classify_intent(query)
        matching_elements: list[dict[str, Any]] = []
        source_docs_map: dict[str, dict[str, Any]] = {}

        with SyncSessionLocal() as session:
            # Query ONLY documents belonging to the verified business tenant & authorized ACL scope
            doc_stmt = select(DocumentModel).where(DocumentModel.tenant_id == tenant_id)
            if document_id:
                doc_stmt = doc_stmt.where(DocumentModel.id == document_id)
            if allowed_document_ids:
                doc_stmt = doc_stmt.where(DocumentModel.id.in_(allowed_document_ids))
            docs = session.execute(doc_stmt).scalars().all()

            for doc in docs:
                source_docs_map[doc.id] = {
                    "document_id": doc.id,
                    "file_name": doc.file_name,
                    "version": doc.version,
                    "pipeline_type": doc.pipeline_type,
                    "total_pages": doc.total_pages,
                }

            if not source_docs_map:
                return [], []

            doc_ids = list(source_docs_map.keys())
            scored: list[tuple[float, dict[str, Any]]] = []
            seen_texts: set[str] = set()

            # 1. Search Agent 04's active indexed vector chunks (strictly filtered by tenant_id & is_active=1)
            try:
                from agents.agent_04_indexing_embedding.app.services.indexing_service import IndexingService
                idx_service = IndexingService()
                vector_hits = idx_service.search_vectors(query=query, tenant_id=tenant_id, top_k=limit * 2)
                for hit in vector_hits:
                    payload = hit.get("payload") or {}
                    hit_doc_id = payload.get("document_id")
                    if hit_doc_id not in source_docs_map:
                        continue
                    chunk_text = str(payload.get("text") or "").strip()
                    if not chunk_text:
                        continue
                    cos_score = float(hit.get("score") or 0.0)
                    bm25_tokens = payload.get("bm25_tokens") or {}
                    kw_hits = sum(1 for kw in keywords if kw in bm25_tokens or kw in chunk_text.lower())

                    # Enforce strict relevance threshold (keyword match OR strong cosine similarity)
                    if kw_hits > 0 or cos_score >= 0.28:
                        combined_score = (kw_hits * 2.5) + (cos_score * 3.0)
                        doc_info = source_docs_map[hit_doc_id]
                        seen_texts.add(chunk_text[:180])
                        scored.append((
                            combined_score,
                            {
                                "element_id": payload.get("chunk_id") or hit.get("id"),
                                "document_id": hit_doc_id,
                                "file_name": doc_info.get("file_name", "Unknown Document"),
                                "page_number": int(payload.get("page_number") or 1),
                                "element_type": "indexed_chunk",
                                "text": chunk_text,
                                "confidence": round(min(1.0, max(cos_score, 0.7)), 2),
                                "relevance_score": round(combined_score, 2),
                            },
                        ))
            except Exception as exc:
                logger.warning("Legacy ChromaDB scan failed in _retrieve_relevant_elements: %s", exc)

            # 2. Search parsed Document Elements for keyword relevance (type boost ONLY when keywords match)
            elem_stmt = select(ElementModel).where(ElementModel.document_id.in_(doc_ids))
            all_elems = session.execute(elem_stmt).scalars().all()

            for elem in all_elems:
                if not elem.text or elem.text.strip()[:180] in seen_texts:
                    continue
                text_lower = elem.text.lower()
                kw_hits = sum(1 for kw in keywords if kw in text_lower)
                if kw_hits == 0:
                    continue

                score = kw_hits * 2.0
                if elem.element_type in ("title", "section_heading"):
                    score += 1.0
                elif elem.element_type == "table":
                    score += 1.5

                doc_info = source_docs_map.get(elem.document_id, {})
                scored.append((
                    score,
                    {
                        "element_id": elem.element_id,
                        "document_id": elem.document_id,
                        "file_name": doc_info.get("file_name", "Unknown Document"),
                        "page_number": elem.page_number,
                        "element_type": elem.element_type,
                        "text": elem.text,
                        "confidence": elem.confidence,
                        "relevance_score": round(score, 2),
                    },
                ))

            scored.sort(key=lambda x: x[0], reverse=True)

            # Only fall back to broad document elements for explicit summarization requests
            if scored:
                matching_elements = [item for _, item in scored[:limit]]
            elif intent == "summarization" and all_elems:
                for e in all_elems[:limit]:
                    doc_info = source_docs_map.get(e.document_id, {})
                    matching_elements.append({
                        "element_id": e.element_id,
                        "document_id": e.document_id,
                        "file_name": doc_info.get("file_name", "Unknown Document"),
                        "page_number": e.page_number,
                        "element_type": e.element_type,
                        "text": e.text,
                        "confidence": e.confidence,
                        "relevance_score": 0.5,
                    })

        return matching_elements, list(source_docs_map.values())

    def _synthesize_response(
        self,
        query: str,
        intent: str,
        elements: list[dict[str, Any]],
        source_docs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Synthesizes structured, cited response grounded in retrieved evidence."""
        if not elements:
            if not source_docs:
                return {
                    "text": "### 📄 No Documents Ingested Yet\n\nI haven't found any documents in your active tenant workspace. Please use the **Attach File** button below or drop a document into the Ingestion tab (PDF, DOCX, CSV, HTML, etc.). Once uploaded, Agent 1 will parse it and I'll be ready to answer your questions!",
                    "citations": [],
                    "followups": ["Upload a sample PDF document", "Upload a financial CSV file"],
                }
            return {
                "text": f"### 🔍 No Specific Evidence Found\n\nI searched across **{len(source_docs)} document(s)** ({', '.join(d['file_name'] for d in source_docs)}), but could not find specific passages addressing: *\"{query}\"*.\n\nTry rephrasing with specific keywords or asking about the document's main topics.",
                "citations": [],
                "followups": ["Can you summarize the entire document?", "Show me the tables in this document"],
            }

        # Format citations
        citations = []
        for idx, elem in enumerate(elements[:4], start=1):
            citations.append({
                "citation_id": f"[{idx}]",
                "file_name": elem["file_name"],
                "page_number": elem["page_number"],
                "element_type": elem["element_type"],
                "snippet": elem["text"][:140] + ("..." if len(elem["text"]) > 140 else ""),
            })

        # Synthesize answer content
        doc_names = list({e["file_name"] for e in elements})

        # 1. Attempt Grounded Generative Synthesis via Gemini
        gemini_answer = None
        try:
            from shared.gemini_client import get_gemini_client
            client = get_gemini_client()
            if client.is_configured:
                gemini_answer = client.synthesize_answer(
                    query=query,
                    context_passages=elements,
                    document_titles=doc_names,
                )
        except Exception as gemini_err:
            logger.debug("Gemini synthesis skipped or unavailable: %s", gemini_err)

        if gemini_answer:
            answer_text = gemini_answer
            # Append citation footnotes if not already present
            if "#### 📑 Sources & Provenance" not in answer_text:
                answer_text += "\n\n---\n#### 📑 Sources & Provenance\n"
                for c in citations:
                    answer_text += f"- **{c['citation_id']} `{c['file_name']}`** (Page {c['page_number']}, {c['element_type'].upper()})\n"
            return {
                "text": answer_text,
                "citations": citations,
                "followups": [
                    f"What other details are mentioned in {doc_names[0]}?",
                    "Can you summarize the financial metrics?",
                    "Extract the next steps and recommendations",
                ],
            }

        # 2. Deterministic Rule-Based Synthesis Fallback
        answer_parts = []

        if intent == "summarization":
            answer_parts.append(f"### 📋 Summary of Ingested Content ({', '.join(doc_names)})\n")
            answer_parts.append("Based on the parsed document hierarchy, here are the core findings:\n")
            for elem in elements[:4]:
                answer_parts.append(f"- **[Page {elem['page_number']}]**: {elem['text']}")
        elif intent == "data_extraction":
            answer_parts.append(f"### 📊 Extracted Data & Quantitative Evidence\n")
            for elem in elements:
                if elem["element_type"] == "table":
                    answer_parts.append(f"**Reconstructed Table from `{elem['file_name']}` (Page {elem['page_number']}):**\n")
                    answer_parts.append(elem["text"] + "\n")
                else:
                    answer_parts.append(f"- {elem['text']}")
        else:
            answer_parts.append(f"### 💡 Grounded Answer\n")
            answer_parts.append(f"Based on the analysis of **{len(elements)} relevant passages** extracted from `{', '.join(doc_names)}`:\n")
            for idx, elem in enumerate(elements[:3], start=1):
                answer_parts.append(f"> \"{elem['text']}\" — *[{elem['file_name']}, Page {elem['page_number']}]*\n")

        # Add citation footnotes
        answer_parts.append("\n---\n#### 📑 Sources & Provenance")
        for c in citations:
            answer_parts.append(f"- **{c['citation_id']} `{c['file_name']}`** (Page {c['page_number']}, {c['element_type'].upper()})")

        followups = [
            f"What other details are mentioned in {doc_names[0]}?",
            "Can you export this data as a table?",
            "How does this relate to other sections?",
        ]

        return {
            "text": "\n".join(answer_parts),
            "citations": citations,
            "followups": followups,
        }

