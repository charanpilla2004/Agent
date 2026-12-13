"""Orchestrating Production Sparse Retrieval Service for Agent 9."""
import hashlib
import json
import time
from typing import Any, Dict, List, Optional
import uuid
from sqlalchemy.orm import Session

from agents.agent_08_dense_retrieval.app.utils.cache import TenantScopedCache
from agents.agent_08_dense_retrieval.app.utils.retry import retry_with_backoff
from agents.agent_09_sparse_retrieval.app.api.schemas.request_schema import (
    SparseAuthorizationContext,
    SparseQueryItem,
    SparseRetrievalRequest,
)
from agents.agent_09_sparse_retrieval.app.api.schemas.response_schema import (
    SparseRetrievalResponse,
    SparseRetrievalStatistics,
    SparseRetrievedCandidate,
    SparseSignalBreakdown,
    SparseSourceMetadata,
)
from agents.agent_09_sparse_retrieval.app.core.config import settings
from agents.agent_09_sparse_retrieval.app.core.constants import SparseRetrievalStatus
from agents.agent_09_sparse_retrieval.app.core.exceptions import Agent9Error, SparseAccessDeniedError, SparseValidationError
from agents.agent_09_sparse_retrieval.app.integrations.search_client import create_search_backend
from agents.agent_09_sparse_retrieval.app.monitoring.audit_logger import log_sparse_audit
from agents.agent_09_sparse_retrieval.app.monitoring.metrics import metrics_recorder
from agents.agent_09_sparse_retrieval.app.monitoring.tracing import resolve_trace_id, start_otel_span
from agents.agent_09_sparse_retrieval.app.nlp.query_analyzer import SparseQueryAnalyzer
from agents.agent_09_sparse_retrieval.app.nlp.terminology import TerminologyManager
from agents.agent_09_sparse_retrieval.app.services.lexical_indexer import LexicalIndexerService
from agents.agent_09_sparse_retrieval.app.services.security_filter import SparseSecurityFilter
from database.models import SparseDocumentModel


class SparseRetrievalService:
    """Executes lexical BM25, phrase, proximity, and exact identifier search cleanly & securely."""

    def __init__(
        self,
        *,
        search_backend: Optional[Any] = None,
        cache: Optional[TenantScopedCache] = None,
        terminology_manager: Optional[TerminologyManager] = None,
    ):
        self.search_backend = search_backend or create_search_backend()
        self.cache = cache or TenantScopedCache(ttl_seconds=settings.CACHE_TTL_SECONDS)
        self.terminology_manager = terminology_manager or TerminologyManager()
        self.query_analyzer = SparseQueryAnalyzer(self.terminology_manager)

    def invalidate_tenant_cache(self, tenant_id: str) -> None:
        # Clear cached search hits after document updates or deletions
        self.cache.clear()

    def _select_queries(self, request: SparseRetrievalRequest) -> List[SparseQueryItem]:
        filtered: List[SparseQueryItem] = []
        for q in request.queries:
            qt = (q.type or "original").strip().lower()
            if qt in {"decomposed", "subquestion"} and not request.decomposition_required:
                continue
            if qt in {"rag_fusion", "multi_query"} and not request.rag_fusion_required:
                continue
            filtered.append(q)
        cands = filtered if filtered else list(request.queries)

        seen: set[str] = set()
        selected: List[SparseQueryItem] = []
        for q in sorted(cands, key=lambda x: (x.priority, x.query_id)):
            norm_k = " ".join(q.text.strip().lower().split())
            if norm_k in seen:
                continue
            seen.add(norm_k)
            if not q.original_query_id:
                q = q.model_copy(update={"original_query_id": request.queries[0].query_id})
            selected.append(q)
        return selected[: settings.MAX_QUERIES_PER_REQUEST]

    @staticmethod
    def _build_candidate(
        hit: Dict[str, Any],
        *,
        qid: str,
        orig_qid: str,
    ) -> SparseRetrievedCandidate:
        rec = hit["record"]
        if isinstance(rec, SparseDocumentModel):
            chunk_id = rec.chunk_id
            parent_chunk_id = rec.parent_chunk_id
            document_id = rec.document_id
            tenant_id = rec.tenant_id
            kb_id = rec.knowledge_base_id
            doc_ver = int(rec.document_version or 1)
            text = rec.body
            src = SparseSourceMetadata(
                document_id=document_id,
                document_name=rec.title or None,
                document_version=doc_ver,
                knowledge_base_id=kb_id,
                domain=rec.domain,
                subdomain=rec.subdomain,
                department=rec.department,
                classification=rec.sensitivity_level,
                language=rec.language,
                page_number=int(rec.page_number or 1),
                section_title=rec.section_heading or None,
                effective_date=rec.effective_date,
                content_hash=rec.content_hash,
            )
        else:
            chunk_id = str(rec.get("chunk_id") or "")
            parent_chunk_id = rec.get("parent_chunk_id")
            document_id = str(rec.get("document_id") or "")
            tenant_id = str(rec.get("tenant_id") or "")
            kb_id = rec.get("knowledge_base_id")
            doc_ver = int(rec.get("document_version") or 1)
            text = str(rec.get("body") or "")
            src = SparseSourceMetadata(
                document_id=document_id,
                document_name=rec.get("title"),
                document_version=doc_ver,
                knowledge_base_id=kb_id,
                domain=rec.get("domain"),
                subdomain=rec.get("subdomain"),
                department=rec.get("department"),
                classification=str(rec.get("sensitivity_level") or "public"),
                language=str(rec.get("language") or "en"),
                page_number=int(rec.get("page_number") or 1),
                section_title=rec.get("section_heading"),
                effective_date=rec.get("effective_date"),
                content_hash=rec.get("content_hash"),
            )

        bm25_raw = float(hit["bm25_raw"])
        lex_rank = int(hit["lexical_rank"])
        sig = SparseSignalBreakdown(
            bm25_raw=bm25_raw,
            exact_keyword_match=bool(hit.get("exact_keyword_match", False)),
            exact_identifier_match=bool(hit.get("exact_identifier_match", False)),
            phrase_match=bool(hit.get("phrase_match", False)),
            proximity_match=bool(hit.get("proximity_match", False)),
            title_match=bool(hit.get("title_match", False)),
            heading_match=bool(hit.get("heading_match", False)),
            lexical_rank=lex_rank,
            fuzzy_match_used=bool(hit.get("fuzzy_match_used", False)),
            boolean_satisfied=bool(hit.get("boolean_satisfied", True)),
            matched_field_boosts=dict(hit.get("matched_field_boosts") or {}),
        )
        return SparseRetrievedCandidate(
            chunk_id=chunk_id,
            parent_chunk_id=parent_chunk_id,
            document_id=document_id,
            tenant_id=tenant_id,
            knowledge_base_id=kb_id,
            document_version=doc_ver,
            query_ids=[qid],
            originating_query_ids=[orig_qid],
            text=text,
            matched_terms=list(hit.get("matched_terms") or []),
            identifier_matches=list(hit.get("identifier_matches") or []),
            bm25_raw=bm25_raw,
            lexical_rank=lex_rank,
            ranking_score=float(hit.get("ranking_score", bm25_raw)),
            signals=sig,
            source=src,
            rank_per_query={qid: lex_rank},
            raw_bm25_per_query={qid: bm25_raw},
        )

    @staticmethod
    def _deduplicate(candidates: List[SparseRetrievedCandidate], top_k: int) -> List[SparseRetrievedCandidate]:
        by_chunk: Dict[str, SparseRetrievedCandidate] = {}
        for c in candidates:
            existing = by_chunk.get(c.chunk_id)
            if existing is None:
                by_chunk[c.chunk_id] = c
                continue
            winner = c if c.ranking_score > existing.ranking_score else existing
            merged_qids = list(dict.fromkeys(existing.query_ids + c.query_ids))
            merged_orig = list(dict.fromkeys(existing.originating_query_ids + c.originating_query_ids))
            merged_terms = list(dict.fromkeys(existing.matched_terms + c.matched_terms))
            merged_ids = list(dict.fromkeys(existing.identifier_matches + c.identifier_matches))
            merged_ranks = {**existing.rank_per_query, **c.rank_per_query}
            merged_scores = {**existing.raw_bm25_per_query, **c.raw_bm25_per_query}
            by_chunk[c.chunk_id] = winner.model_copy(
                update={
                    "query_ids": merged_qids,
                    "originating_query_ids": merged_orig,
                    "matched_terms": merged_terms,
                    "identifier_matches": merged_ids,
                    "rank_per_query": merged_ranks,
                    "raw_bm25_per_query": merged_scores,
                }
            )
        deduped = list(by_chunk.values())
        deduped.sort(
            key=lambda x: (
                -x.ranking_score,
                -int(x.signals.exact_identifier_match),
                -x.bm25_raw,
                x.chunk_id,
            )
        )
        final = deduped[: max(1, top_k)]
        for i, item in enumerate(final, start=1):
            final[i - 1] = item.model_copy(
                update={
                    "lexical_rank": i,
                    "signals": item.signals.model_copy(update={"lexical_rank": i}),
                }
            )
        return final

    def retrieve(
        self,
        db: Session,
        request: SparseRetrievalRequest,
        *,
        verified_identity: Optional[SparseAuthorizationContext] = None,
    ) -> SparseRetrievalResponse:
        total_start = time.perf_counter()
        retrieval_id = request.retrieval_id or f"sret_{uuid.uuid4().hex[:12]}"
        trace_id = resolve_trace_id(request.trace_id)
        index_name = (request.retrieval_preferences.index_name or settings.SPARSE_INDEX_NAME).strip()

        if not request.tenant_id or not request.tenant_id.strip():
            raise SparseAccessDeniedError("Missing tenant_id: unrestricted sparse search is forbidden.")

        with start_otel_span(
            "agent_09.sparse_retrieval",
            attributes={"request_id": request.request_id, "retrieval_id": retrieval_id, "tenant_id": request.tenant_id},
        ):
            scope = SparseSecurityFilter.resolve_scope(db, request, verified_identity=verified_identity)
            if not request.sparse_required:
                return SparseRetrievalResponse(
                    status=SparseRetrievalStatus.NO_RESULTS,
                    request_id=request.request_id,
                    retrieval_id=retrieval_id,
                    tenant_id=scope.tenant_id,
                    original_query=request.original_query or request.queries[0].text,
                    index_name=index_name,
                    index_version=settings.SPARSE_INDEX_VERSION,
                    analyzer_version=settings.SPARSE_ANALYZER_VERSION,
                    warnings=["Skipped sparse search because upstream Agent 6 set sparse_required=False."],
                    trace_id=trace_id,
                )

            if settings.AUTO_SYNC_FROM_CHUNKS_DB:
                LexicalIndexerService.sync_tenant_from_chunks_db(
                    db, tenant_id=scope.tenant_id, index_name=index_name
                )

            queries = self._select_queries(request)
            top_k = min(request.retrieval_preferences.top_k, settings.MAX_TOP_K)
            overfetch = min(int(round(top_k * settings.CANDIDATE_OVERFETCH_MULTIPLIER)), settings.MAX_TOP_K * 2)

            qp_start = time.perf_counter()
            analyzed_map = {
                q.query_id: self.query_analyzer.analyze(
                    q.text,
                    tenant_id=scope.tenant_id,
                    kb_ids=list(scope.authorized_knowledge_base_ids) or request.knowledge_base_ids,
                    domain=request.retrieval_preferences.domain_hint,
                    enable_synonyms=request.retrieval_preferences.synonym_expansion,
                    enable_boolean=request.retrieval_preferences.boolean_mode,
                )
                for q in queries
            }
            qp_ms = (time.perf_counter() - qp_start) * 1000.0

            filter_hash = hashlib.sha256(
                json.dumps(
                    {"mf": request.metadata_filters, "df": sorted(request.document_filters)},
                    sort_keys=True,
                    default=str,
                ).encode("utf-8")
            ).hexdigest()[:16]

            s_start = time.perf_counter()
            per_query_cands: Dict[str, List[SparseRetrievedCandidate]] = {}
            all_cands: List[SparseRetrievedCandidate] = []
            errors: List[str] = []
            succeeded = 0
            failed = 0
            cache_hits = 0
            total_raw = 0

            for q in queries:
                analyzed = analyzed_map[q.query_id]
                ckey = TenantScopedCache.build_search_key(
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                    roles=scope.user_roles,
                    kb_ids=list(scope.authorized_knowledge_base_ids),
                    collection_name=index_name,
                    query_text=q.text,
                    top_k=overfetch,
                    filters_hash=filter_hash,
                )
                cached_cands = self.cache.get(ckey)
                if cached_cands is not None:
                    per_query_cands[q.query_id] = cached_cands
                    all_cands.extend(cached_cands)
                    total_raw += len(cached_cands)
                    succeeded += 1
                    cache_hits += 1
                    metrics_recorder.record_cache_hit()
                    continue

                try:
                    raw_hits = retry_with_backoff(
                        lambda: self.search_backend.search(
                            db,
                            index_name=index_name,
                            scope=scope,
                            analyzed_query=analyzed,
                            preferences=request.retrieval_preferences,
                            metadata_filters=request.metadata_filters,
                            document_filters=request.document_filters,
                            top_k=overfetch,
                        ),
                        max_retries=settings.MAX_RETRIES,
                        backoff_base=settings.RETRY_BACKOFF_BASE,
                    )
                    cands = [
                        self._build_candidate(h, qid=q.query_id, orig_qid=q.original_query_id or q.query_id)
                        for h in raw_hits
                    ]
                    self.cache.set(ckey, cands)
                    per_query_cands[q.query_id] = cands
                    all_cands.extend(cands)
                    total_raw += len(cands)
                    succeeded += 1
                except Agent9Error as exc:
                    failed += 1
                    errors.append(f"Query '{q.query_id}' failed: {exc.message}")
                    metrics_recorder.record_failure(exc.error_code)
                except Exception as exc:
                    failed += 1
                    errors.append(f"Query '{q.query_id}' failed: {exc}")
                    metrics_recorder.record_failure("SEARCH_BACKEND_ERROR")

            s_ms = (time.perf_counter() - s_start) * 1000.0
            final_results = self._deduplicate(all_cands, top_k=top_k)

            if succeeded == 0 and failed > 0:
                status_val = SparseRetrievalStatus.FAILED
            elif not final_results:
                status_val = SparseRetrievalStatus.NO_RESULTS
            elif failed > 0:
                status_val = SparseRetrievalStatus.PARTIAL_SUCCESS
            else:
                status_val = SparseRetrievalStatus.SUCCESS

            bm25_scores = [c.bm25_raw for c in final_results]
            total_ms = (time.perf_counter() - total_start) * 1000.0
            primary_analyzed = analyzed_map[queries[0].query_id]

            stats = SparseRetrievalStatistics(
                queries_processed=len(queries),
                queries_succeeded=succeeded,
                queries_failed=failed,
                total_candidates=total_raw,
                final_candidates=len(final_results),
                cache_hits=cache_hits,
                query_processing_latency_ms=round(qp_ms, 2),
                search_latency_ms=round(s_ms, 2),
                total_latency_ms=round(total_ms, 2),
                min_bm25=round(min(bm25_scores), 6) if bm25_scores else None,
                max_bm25=round(max(bm25_scores), 6) if bm25_scores else None,
                mean_bm25=round(sum(bm25_scores) / len(bm25_scores), 6) if bm25_scores else None,
            )

            metrics_recorder.record_retrieval(
                tenant_id=scope.tenant_id,
                status=status_val.value,
                qp_ms=qp_ms,
                search_ms=s_ms,
                final_count=len(final_results),
                bm25_scores=bm25_scores,
            )
            log_sparse_audit(
                request_id=request.request_id,
                retrieval_id=retrieval_id,
                trace_id=trace_id,
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                index_name=index_name,
                status=status_val.value,
                queries_count=len(queries),
                final_candidates=len(final_results),
                latency_ms=total_ms,
            )

            return SparseRetrievalResponse(
                status=status_val,
                request_id=request.request_id,
                retrieval_id=retrieval_id,
                tenant_id=scope.tenant_id,
                original_query=request.original_query or primary_analyzed.original_query,
                normalized_query=primary_analyzed.normalized.normalized_query,
                index_name=index_name,
                index_version=settings.SPARSE_INDEX_VERSION,
                analyzer_version=settings.SPARSE_ANALYZER_VERSION,
                results=final_results,
                per_query_results=per_query_cands,
                statistics=stats,
                errors=errors,
                trace_id=trace_id,
                metadata={
                    "extracted_identifiers": primary_analyzed.identifier_values,
                    "ambiguous_dates": [
                        {"original": d.original, "candidates": d.candidate_isos}
                        for d in primary_analyzed.entities.dates
                        if d.ambiguous
                    ],
                    "ambiguous_acronyms": (
                        primary_analyzed.terminology.ambiguous_acronyms if primary_analyzed.terminology else []
                    ),
                },
            )
