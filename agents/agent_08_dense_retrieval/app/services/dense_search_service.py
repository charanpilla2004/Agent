"""Orchestrating Dense Retrieval Service coordinating all Agent 8 stages."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid
from sqlalchemy.orm import Session

from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import (
    DenseQueryItem,
    DenseRetrievalRequest,
    TrustedAuthorizationContext,
)
from agents.agent_08_dense_retrieval.app.api.schemas.response_schema import (
    DenseRetrievalResponse,
    RetrievalStatistics,
    RetrievedCandidate,
)
from agents.agent_08_dense_retrieval.app.api.schemas.retrieval_schema import (
    CollectionInfo,
    EmbeddingModelConfig,
    SearchStrategyConfig,
    VectorFilterSpec,
)
from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.core.constants import RepresentationMode
from agents.agent_08_dense_retrieval.app.core.exceptions import Agent8Error
from agents.agent_08_dense_retrieval.app.integrations.embedding_provider import Agent8EmbeddingProvider
from agents.agent_08_dense_retrieval.app.integrations.vector_store_client import VectorStoreClient
from agents.agent_08_dense_retrieval.app.monitoring.audit_logger import log_retrieval_audit
from agents.agent_08_dense_retrieval.app.monitoring.metrics import metrics_recorder
from agents.agent_08_dense_retrieval.app.monitoring.tracing import resolve_trace_id, start_otel_span
from agents.agent_08_dense_retrieval.app.repositories.collection_repository import CollectionRepository
from agents.agent_08_dense_retrieval.app.repositories.metadata_repository import MetadataRepository
from agents.agent_08_dense_retrieval.app.services.authorization_service import AuthorizationService
from agents.agent_08_dense_retrieval.app.services.candidate_selector import CandidateSelector
from agents.agent_08_dense_retrieval.app.services.collection_resolver import CollectionResolver
from agents.agent_08_dense_retrieval.app.services.embedding_config_resolver import EmbeddingConfigResolver
from agents.agent_08_dense_retrieval.app.services.execution_plan_resolver import ExecutionPlanResolver
from agents.agent_08_dense_retrieval.app.services.filter_builder import DynamicFilterBuilder
from agents.agent_08_dense_retrieval.app.services.metadata_enricher import MetadataEnricher
from agents.agent_08_dense_retrieval.app.services.parent_child_resolver import ParentChildResolver
from agents.agent_08_dense_retrieval.app.services.query_embedding_service import QueryEmbeddingService
from agents.agent_08_dense_retrieval.app.services.request_validator import RequestValidator
from agents.agent_08_dense_retrieval.app.services.result_validator import ResultValidator
from agents.agent_08_dense_retrieval.app.services.score_processor import ScoreProcessor
from agents.agent_08_dense_retrieval.app.services.search_strategy_resolver import SearchStrategyResolver
from agents.agent_08_dense_retrieval.app.services.tenant_security_resolver import TenantSecurityResolver
from agents.agent_08_dense_retrieval.app.utils.cache import TenantScopedCache
from agents.agent_08_dense_retrieval.app.utils.retry import CircuitBreaker, retry_with_backoff


class DenseRetrievalService:
    """Production Dense Retrieval Agent executing multi-tenant vector similarity retrieval."""

    def __init__(
        self,
        *,
        vector_client: Optional[VectorStoreClient] = None,
        embedding_provider: Optional[Agent8EmbeddingProvider] = None,
        embedding_cache: Optional[TenantScopedCache] = None,
        search_cache: Optional[TenantScopedCache] = None,
        model_registry_override: Optional[Dict[str, dict]] = None,
    ):
        self.vector_client = vector_client or VectorStoreClient()
        self.embedding_provider = embedding_provider or Agent8EmbeddingProvider()
        self.embedding_cache = embedding_cache or TenantScopedCache(ttl_seconds=settings.EMBEDDING_CACHE_TTL)
        self.search_cache = search_cache or TenantScopedCache(ttl_seconds=settings.EMBEDDING_CACHE_TTL)
        self.search_circuit_breaker = CircuitBreaker(
            failure_threshold=settings.CIRCUIT_BREAKER_FAILURE_THRESHOLD,
            reset_timeout_seconds=settings.CIRCUIT_BREAKER_RESET_SECONDS,
        )
        self.embedding_config_resolver = EmbeddingConfigResolver(registry_override=model_registry_override)
        self.query_embedding_service = QueryEmbeddingService(
            provider=self.embedding_provider,
            cache=self.embedding_cache,
        )
        self.collection_resolver = CollectionResolver(CollectionRepository(self.vector_client))

    def execute(
        self,
        db: Session,
        request: DenseRetrievalRequest,
        *,
        verified_identity: Optional[TrustedAuthorizationContext] = None,
    ) -> DenseRetrievalResponse:
        total_start = time.perf_counter()
        retrieval_id = request.retrieval_id or f"ret_{uuid.uuid4().hex[:12]}"
        trace_id = resolve_trace_id(request.trace_id)

        with start_otel_span(
            "agent_08.dense_retrieval",
            attributes={
                "request_id": request.request_id,
                "retrieval_id": retrieval_id,
                "tenant_id": request.tenant_id,
                "trace_id": trace_id,
            },
        ):
            # 1. Request Intake Validation
            validated_req = RequestValidator.validate(request)

            # 2. Execution Plan Resolution (honor Agent 6/7 decomposition & rag_fusion flags)
            queries = ExecutionPlanResolver.resolve_queries(validated_req)

            # 3. Fail-Closed Tenant & Authorization Scope Resolution
            scope = TenantSecurityResolver.resolve_scope(
                db, validated_req, verified_identity=verified_identity
            )

            # 4. Embedding Configuration Resolution
            model_cfg = self.embedding_config_resolver.resolve(
                db,
                tenant_id=scope.tenant_id,
                requested_model_id=validated_req.retrieval_preferences.model_id,
                requested_collection=validated_req.retrieval_preferences.collection_name,
            )

            # 5. Query Preprocessing & Dense Embedding Generation (NO doc re-embedding)
            emb_start = time.perf_counter()
            query_vectors, emb_cache_hits = self.query_embedding_service.embed_queries(
                tenant_id=scope.tenant_id,
                queries=queries,
                model_cfg=model_cfg,
            )
            emb_latency_ms = (time.perf_counter() - emb_start) * 1000.0

            # 6. Vector Collection Resolution & Compatibility Check
            collection_info = self.collection_resolver.resolve(
                db,
                tenant_id=scope.tenant_id,
                model_cfg=model_cfg,
                requested_collection=validated_req.retrieval_preferences.collection_name,
                knowledge_base_ids=list(scope.authorized_knowledge_base_ids) or validated_req.knowledge_base_ids,
            )

            # 7. Dynamic Security + Metadata Filter Construction
            has_reg_docs = bool(
                MetadataRepository.get_active_documents_for_tenant(db, scope.tenant_id)
            )
            filter_spec = DynamicFilterBuilder.build(
                scope=scope,
                request=validated_req,
                has_registry_docs=has_reg_docs,
            )

            # 8. Search Strategy Resolution
            strategy = SearchStrategyResolver.resolve(
                request=validated_req,
                model_cfg=model_cfg,
                collection_info=collection_info,
            )

            # 9. Bounded-Concurrency Vector Search Execution with Partial Failure Support
            search_start = time.perf_counter()
            raw_hits_by_qid, search_cache_hits, errors, queries_succeeded, queries_failed = self._execute_searches(
                scope=scope,
                queries=queries,
                query_vectors=query_vectors,
                collection_info=collection_info,
                filter_spec=filter_spec,
                strategy=strategy,
            )
            search_latency_ms = (time.perf_counter() - search_start) * 1000.0

            # 10 & 11. Fail-Closed Post-Search ACL Filtering & Metadata Enrichment
            all_candidates: List[RetrievedCandidate] = []
            per_query_candidates: Dict[str, List[RetrievedCandidate]] = {}
            total_raw_candidates = 0

            for q in queries:
                raw_hits = raw_hits_by_qid.get(q.query_id, [])
                authorized_hits = AuthorizationService.filter_authorized_hits(db, scope, raw_hits)
                total_raw_candidates += len(authorized_hits)

                enriched = MetadataEnricher.build_candidates(
                    db,
                    tenant_id=scope.tenant_id,
                    query_id=q.query_id,
                    originating_query_id=q.original_query_id or q.query_id,
                    hits=authorized_hits,
                    model_cfg=model_cfg,
                    collection_info=collection_info,
                    representation=validated_req.retrieval_preferences.representation,
                )
                per_query_candidates[q.query_id] = enriched
                all_candidates.extend(enriched)

            # 12. Candidate Deduplication & Top-K Selection (NO RRF)
            selected = CandidateSelector.select(
                all_candidates,
                top_k=strategy.top_k,
                minimum_score=validated_req.retrieval_preferences.minimum_score,
                max_per_document=validated_req.retrieval_preferences.max_per_document,
            )

            # 13. Parent-Child Expansion & Re-Authorization
            expanded_candidates, parent_count, warnings = ParentChildResolver.resolve(
                db,
                scope=scope,
                candidates=selected,
                representation=validated_req.retrieval_preferences.representation,
                parent_expansion_enabled=validated_req.retrieval_preferences.parent_expansion,
            )

            # 14. Score Diagnostics (preserves raw dense similarity scores)
            score_diag = ScoreProcessor.analyze(expanded_candidates)

            total_latency_ms = (time.perf_counter() - total_start) * 1000.0
            status = ResultValidator.resolve_status(
                candidates=expanded_candidates,
                queries_succeeded=queries_succeeded,
                queries_failed=queries_failed,
                is_low_confidence=bool(score_diag["is_low_confidence"]),
            )

            stats = RetrievalStatistics(
                queries_processed=len(queries),
                queries_succeeded=queries_succeeded,
                queries_failed=queries_failed,
                total_candidates=total_raw_candidates,
                final_candidates=len(expanded_candidates),
                parent_chunks_expanded=parent_count,
                cache_hits=emb_cache_hits + search_cache_hits,
                embedding_latency_ms=round(emb_latency_ms, 2),
                search_latency_ms=round(search_latency_ms, 2),
                total_latency_ms=round(total_latency_ms, 2),
                min_score=score_diag["min_score"],  # type: ignore[arg-type]
                max_score=score_diag["max_score"],  # type: ignore[arg-type]
                mean_score=score_diag["mean_score"],  # type: ignore[arg-type]
            )

            response = DenseRetrievalResponse(
                request_id=validated_req.request_id,
                retrieval_id=retrieval_id,
                tenant_id=scope.tenant_id,
                status=status,
                results=expanded_candidates,
                per_query_results=per_query_candidates,
                statistics=stats,
                errors=errors,
                warnings=warnings,
                trace_id=trace_id,
            )
            response = ResultValidator.validate_response(response)

            metrics_recorder.record_request(
                tenant_id=scope.tenant_id,
                status=response.status.value,
                embedding_ms=emb_latency_ms,
                search_ms=search_latency_ms,
                total_ms=total_latency_ms,
                final_count=len(response.results),
            )
            log_retrieval_audit(
                request_id=validated_req.request_id,
                retrieval_id=retrieval_id,
                trace_id=trace_id,
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                collection_name=collection_info.collection_name,
                embedding_model=model_cfg.model_name,
                status=response.status.value,
                queries_count=len(queries),
                final_candidates_count=len(response.results),
                latency_ms=total_latency_ms,
                applied_kb_ids=list(scope.authorized_knowledge_base_ids),
                warnings=warnings,
            )
            return response

    def _execute_searches(
        self,
        *,
        scope: TrustedAuthorizationContext,
        queries: List[DenseQueryItem],
        query_vectors: Dict[str, List[float]],
        collection_info: CollectionInfo,
        filter_spec: VectorFilterSpec,
        strategy: SearchStrategyConfig,
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], int, List[str], int, int]:
        filter_hash = hashlib.sha256(
            json.dumps(filter_spec.model_dump(), sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]

        hits_by_qid: Dict[str, List[Dict[str, Any]]] = {}
        errors: List[str] = []
        cache_hits = 0
        uncached: List[DenseQueryItem] = []

        for q in queries:
            s_key = TenantScopedCache.build_search_key(
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                roles=scope.user_roles,
                kb_ids=list(scope.authorized_knowledge_base_ids),
                collection_name=collection_info.collection_name,
                query_text=q.text,
                top_k=strategy.overfetch_top_k,
                filters_hash=filter_hash,
            )
            cached = self.search_cache.get(s_key)
            if cached is not None:
                hits_by_qid[q.query_id] = cached
                cache_hits += 1
                metrics_recorder.record_cache_hit("search", 1)
            else:
                uncached.append(q)

        succeeded = len(hits_by_qid)
        failed = 0

        def _search_one(q_item: DenseQueryItem) -> List[Dict[str, Any]]:
            vec = query_vectors[q_item.query_id]

            def _do_call() -> List[Dict[str, Any]]:
                return self.vector_client.search_dense(
                    collection_name=collection_info.collection_name,
                    query_vector=vec,
                    filter_spec=filter_spec,
                    top_k=strategy.overfetch_top_k,
                    distance_metric=str(getattr(strategy.distance_metric, "value", strategy.distance_metric)),
                    include_payload=strategy.include_payload,
                )

            return retry_with_backoff(
                _do_call,
                max_retries=settings.MAX_RETRIES,
                backoff_base=settings.RETRY_BACKOFF_BASE,
                circuit_breaker=self.search_circuit_breaker,
                on_retry=lambda *_: metrics_recorder.record_retry("search"),
            )

        if len(uncached) == 1:
            q_only = uncached[0]
            try:
                res = _search_one(q_only)
                hits_by_qid[q_only.query_id] = res
                succeeded += 1
                s_key = TenantScopedCache.build_search_key(
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                    roles=scope.user_roles,
                    kb_ids=list(scope.authorized_knowledge_base_ids),
                    collection_name=collection_info.collection_name,
                    query_text=q_only.text,
                    top_k=strategy.overfetch_top_k,
                    filters_hash=filter_hash,
                )
                self.search_cache.set(s_key, res)
            except Agent8Error as exc:
                failed += 1
                errors.append(f"Query '{q_only.query_id}' failed: {exc.message}")
                metrics_recorder.record_failure(exc.status_code_enum.value)
            except Exception as exc:
                failed += 1
                errors.append(f"Query '{q_only.query_id}' failed: {exc}")
                metrics_recorder.record_failure("RETRIEVAL_FAILED")
        elif uncached:
            workers = min(len(uncached), settings.MAX_CONCURRENT_SEARCHES)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {pool.submit(_search_one, q): q for q in uncached}
                try:
                    for fut in as_completed(future_map, timeout=strategy.timeout_seconds):
                        q_item = future_map[fut]
                        try:
                            res = fut.result()
                            hits_by_qid[q_item.query_id] = res
                            succeeded += 1
                            s_key = TenantScopedCache.build_search_key(
                                tenant_id=scope.tenant_id,
                                user_id=scope.user_id,
                                roles=scope.user_roles,
                                kb_ids=list(scope.authorized_knowledge_base_ids),
                                collection_name=collection_info.collection_name,
                                query_text=q_item.text,
                                top_k=strategy.overfetch_top_k,
                                filters_hash=filter_hash,
                            )
                            self.search_cache.set(s_key, res)
                        except Agent8Error as exc:
                            failed += 1
                            errors.append(f"Query '{q_item.query_id}' failed: {exc.message}")
                            metrics_recorder.record_failure(exc.status_code_enum.value)
                        except Exception as exc:
                            failed += 1
                            errors.append(f"Query '{q_item.query_id}' failed: {exc}")
                            metrics_recorder.record_failure("RETRIEVAL_FAILED")
                except FuturesTimeoutError:
                    pending = [q for fut, q in future_map.items() if not fut.done()]
                    failed += len(pending)
                    for q_item in pending:
                        errors.append(f"Query '{q_item.query_id}' timed out after {strategy.timeout_seconds}s.")
                    metrics_recorder.record_failure("TIMEOUT")

        return hits_by_qid, cache_hits, errors, succeeded, failed
