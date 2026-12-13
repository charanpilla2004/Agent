"""Upstream Result Collector bridging Agent 08 (Dense) & Agent 09 (Sparse) Contracts cleanly."""
from typing import Any, Dict, List, Optional, Tuple

from agents.agent_10_hybrid_retrieval_fusion.app.exceptions.fusion_exceptions import FusionExecutionError
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_request import HybridFusionRequest
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.query_context import (
    QueryVariantInfo,
    RetrieverExecutionEnvelope,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import (
    RawRetrievalCandidate,
    RetrieverType,
)


class ResultCollector:
    """Adapts Dense (Agent 08) & Sparse (Agent 09) outputs into unified RawRetrievalCandidate objects."""

    @staticmethod
    def adapt_agent08_dense(
        dense_response: Any,
        *,
        variants_by_qid: Dict[str, QueryVariantInfo],
        default_exec_id: str,
    ) -> Tuple[List[RawRetrievalCandidate], RetrieverExecutionEnvelope]:
        status_obj = getattr(dense_response, "status", None)
        status_str = getattr(status_obj, "value", None) or str(status_obj or "SUCCESS")
        exec_id = str(getattr(dense_response, "retrieval_id", None) or default_exec_id)
        tenant_id = str(getattr(dense_response, "tenant_id", "") or "")
        errs = list(getattr(dense_response, "errors", []) or [])

        per_query = dict(getattr(dense_response, "per_query_results", {}) or {})
        items: List[RawRetrievalCandidate] = []

        if per_query:
            for qid, cands in per_query.items():
                vinfo = variants_by_qid.get(str(qid))
                qtype = vinfo.query_type if vinfo else "original"
                qweight = vinfo.weight if (vinfo and vinfo.weight is not None) else 1.0
                is_hyde = bool(vinfo.is_hyde) if vinfo else False
                subq = vinfo.subquestion_id if vinfo else None
                for rank_idx, cand in enumerate(cands, start=1):
                    src = cand.source
                    rmeta = cand.retrieval_metadata
                    orig_rank = int((rmeta.rank_per_query or {}).get(str(qid), rank_idx))
                    orig_score = float((rmeta.raw_scores_per_query or {}).get(str(qid), cand.similarity_score))
                    items.append(
                        RawRetrievalCandidate(
                            chunk_id=cand.chunk_id,
                            parent_chunk_id=cand.parent_chunk_id,
                            document_id=src.document_id,
                            tenant_id=tenant_id,
                            knowledge_base_id=src.knowledge_base_id,
                            document_version=int(src.document_version or 1),
                            chunk_version=str(src.ingestion_version or "v1"),
                            query_id=str(qid),
                            subquestion_id=subq,
                            query_type=qtype,
                            query_weight=qweight,
                            retriever=RetrieverType.DENSE,
                            original_rank=max(1, orig_rank),
                            original_score=orig_score,
                            score_type="cosine_similarity",
                            retrieval_execution_id=exec_id,
                            is_hyde=is_hyde,
                            text=cand.parent_text or cand.text,
                            parent_text=cand.parent_text,
                            source_metadata=src.model_dump(),
                            retriever_metadata=rmeta.model_dump(),
                        )
                    )
        else:
            for rank_idx, cand in enumerate(list(getattr(dense_response, "results", []) or []), start=1):
                src = cand.source
                rmeta = cand.retrieval_metadata
                qid = str((cand.query_ids or ["Q-DENSE"])[0])
                vinfo = variants_by_qid.get(qid)
                items.append(
                    RawRetrievalCandidate(
                        chunk_id=cand.chunk_id,
                        parent_chunk_id=cand.parent_chunk_id,
                        document_id=src.document_id,
                        tenant_id=tenant_id,
                        knowledge_base_id=src.knowledge_base_id,
                        document_version=int(src.document_version or 1),
                        chunk_version=str(src.ingestion_version or "v1"),
                        query_id=qid,
                        subquestion_id=vinfo.subquestion_id if vinfo else None,
                        query_type=vinfo.query_type if vinfo else "original",
                        query_weight=(vinfo.weight if vinfo and vinfo.weight is not None else 1.0),
                        retriever=RetrieverType.DENSE,
                        original_rank=rank_idx,
                        original_score=float(cand.similarity_score),
                        score_type="cosine_similarity",
                        retrieval_execution_id=exec_id,
                        is_hyde=bool(vinfo.is_hyde) if vinfo else False,
                        text=cand.parent_text or cand.text,
                        parent_text=cand.parent_text,
                        source_metadata=src.model_dump(),
                        retriever_metadata=rmeta.model_dump(),
                    )
                )

        env = RetrieverExecutionEnvelope(
            retriever="dense",
            execution_id=exec_id,
            status=status_str.upper(),
            timed_out=(status_str.upper() == "TIMEOUT"),
            error_message="; ".join(errs) if errs else None,
            raw_count=len(items),
        )
        return items, env

    @staticmethod
    def adapt_agent09_sparse(
        sparse_response: Any,
        *,
        variants_by_qid: Dict[str, QueryVariantInfo],
        default_exec_id: str,
    ) -> Tuple[List[RawRetrievalCandidate], RetrieverExecutionEnvelope]:
        status_obj = getattr(sparse_response, "status", None)
        status_str = getattr(status_obj, "value", None) or str(status_obj or "SUCCESS")
        exec_id = str(getattr(sparse_response, "retrieval_id", None) or default_exec_id)
        tenant_id = str(getattr(sparse_response, "tenant_id", "") or "")
        errs = list(getattr(sparse_response, "errors", []) or [])

        per_query = dict(getattr(sparse_response, "per_query_results", {}) or {})
        items: List[RawRetrievalCandidate] = []

        if per_query:
            for qid, cands in per_query.items():
                vinfo = variants_by_qid.get(str(qid))
                qtype = vinfo.query_type if vinfo else "original"
                qweight = vinfo.weight if (vinfo and vinfo.weight is not None) else 1.0
                subq = vinfo.subquestion_id if vinfo else None
                for rank_idx, cand in enumerate(cands, start=1):
                    orig_rank = int((cand.rank_per_query or {}).get(str(qid), cand.lexical_rank or rank_idx))
                    orig_bm25 = float((cand.raw_bm25_per_query or {}).get(str(qid), cand.bm25_raw))
                    items.append(
                        RawRetrievalCandidate(
                            chunk_id=cand.chunk_id,
                            parent_chunk_id=cand.parent_chunk_id,
                            document_id=cand.document_id,
                            tenant_id=cand.tenant_id or tenant_id,
                            knowledge_base_id=cand.knowledge_base_id,
                            document_version=int(cand.document_version or 1),
                            chunk_version=str(getattr(sparse_response, "index_version", "v1") or "v1"),
                            query_id=str(qid),
                            subquestion_id=subq,
                            query_type=qtype,
                            query_weight=qweight,
                            retriever=RetrieverType.SPARSE,
                            original_rank=max(1, orig_rank),
                            original_score=orig_bm25,
                            score_type="bm25_raw",
                            retrieval_execution_id=exec_id,
                            is_hyde=False,
                            text=cand.text,
                            source_metadata=cand.source.model_dump(),
                            retriever_metadata={
                                "signals": cand.signals.model_dump(),
                                "matched_terms": cand.matched_terms,
                                "identifier_matches": cand.identifier_matches,
                            },
                        )
                    )
        else:
            for rank_idx, cand in enumerate(list(getattr(sparse_response, "results", []) or []), start=1):
                qid = str((cand.query_ids or ["Q-SPARSE"])[0])
                vinfo = variants_by_qid.get(qid)
                items.append(
                    RawRetrievalCandidate(
                        chunk_id=cand.chunk_id,
                        parent_chunk_id=cand.parent_chunk_id,
                        document_id=cand.document_id,
                        tenant_id=cand.tenant_id or tenant_id,
                        knowledge_base_id=cand.knowledge_base_id,
                        document_version=int(cand.document_version or 1),
                        chunk_version=str(getattr(sparse_response, "index_version", "v1") or "v1"),
                        query_id=qid,
                        subquestion_id=vinfo.subquestion_id if vinfo else None,
                        query_type=vinfo.query_type if vinfo else "original",
                        query_weight=(vinfo.weight if vinfo and vinfo.weight is not None else 1.0),
                        retriever=RetrieverType.SPARSE,
                        original_rank=int(cand.lexical_rank or rank_idx),
                        original_score=float(cand.bm25_raw),
                        score_type="bm25_raw",
                        retrieval_execution_id=exec_id,
                        is_hyde=False,
                        text=cand.text,
                        source_metadata=cand.source.model_dump(),
                        retriever_metadata={
                            "signals": cand.signals.model_dump(),
                            "matched_terms": cand.matched_terms,
                            "identifier_matches": cand.identifier_matches,
                        },
                    )
                )

        env = RetrieverExecutionEnvelope(
            retriever="sparse",
            execution_id=exec_id,
            status=status_str.upper(),
            timed_out=(status_str.upper() == "TIMEOUT"),
            error_message="; ".join(errs) if errs else None,
            raw_count=len(items),
        )
        return items, env

    @staticmethod
    def evaluate_retriever_health(
        request: HybridFusionRequest,
        dense_env: RetrieverExecutionEnvelope,
        sparse_env: RetrieverExecutionEnvelope,
        dense_count: int,
        sparse_count: int,
    ) -> Tuple[bool, List[str]]:
        """Handles all 9 execution/failure combinations gracefully without fabricating hits."""
        fail_states = {"FAILED", "RETRIEVAL_FAILED", "TIMEOUT", "EMBEDDING_FAILED", "COLLECTION_NOT_FOUND"}
        dense_failed = dense_env.status in fail_states or dense_env.timed_out
        sparse_failed = sparse_env.status in fail_states or sparse_env.timed_out
        warnings: List[str] = []

        if dense_failed and sparse_failed and dense_count == 0 and sparse_count == 0:
            if request.fusion_config.fail_if_both_retrievers_fail:
                raise FusionExecutionError(
                    "Both dense and sparse retrievers failed; cannot fabricate hybrid results.",
                    details={"dense_error": dense_env.error_message, "sparse_error": sparse_env.error_message},
                )

        partial = dense_failed or sparse_failed or dense_env.status == "PARTIAL_SUCCESS" or sparse_env.status == "PARTIAL_SUCCESS"
        if partial and not request.fusion_config.allow_partial_results:
            raise FusionExecutionError(
                "Partial retrieval disabled and at least one retriever failed.",
                details={"dense_status": dense_env.status, "sparse_status": sparse_env.status},
            )

        if dense_failed:
            warnings.append(f"Dense retriever partial/failure ({dense_env.status}): {dense_env.error_message or 'degraded'}")
        if sparse_failed:
            warnings.append(f"Sparse retriever partial/failure ({sparse_env.status}): {sparse_env.error_message or 'degraded'}")

        return partial, warnings
