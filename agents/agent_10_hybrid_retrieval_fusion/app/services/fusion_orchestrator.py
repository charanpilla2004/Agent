"""End-to-End Orchestrator Service for Agent 10 Hybrid Retrieval & Fusion."""
import hashlib
import json
import time
from typing import Optional
import uuid

from agents.agent_08_dense_retrieval.app.utils.cache import TenantScopedCache
from agents.agent_10_hybrid_retrieval_fusion.app.config.settings import settings
from agents.agent_10_hybrid_retrieval_fusion.app.monitoring.fusion_logger import log_fusion_event
from agents.agent_10_hybrid_retrieval_fusion.app.monitoring.metrics import metrics_recorder
from agents.agent_10_hybrid_retrieval_fusion.app.monitoring.tracing import resolve_trace_id, start_otel_span
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_request import HybridFusionRequest
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_response import (
    FusionExecutionMetadata,
    FusionMetadata,
    FusionStatus,
    HybridFusionResponse,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.query_context import RetrieverExecutionEnvelope
from agents.agent_10_hybrid_retrieval_fusion.app.services.candidate_builder import CandidateBuilder, OutputValidator
from agents.agent_10_hybrid_retrieval_fusion.app.services.deduplication_service import DeduplicationService
from agents.agent_10_hybrid_retrieval_fusion.app.services.input_validator import InputValidator
from agents.agent_10_hybrid_retrieval_fusion.app.services.multi_query_fusion import MultiQueryFusionService
from agents.agent_10_hybrid_retrieval_fusion.app.services.ranking_service import RankingService
from agents.agent_10_hybrid_retrieval_fusion.app.services.result_collector import ResultCollector
from agents.agent_10_hybrid_retrieval_fusion.app.services.score_handler import ScoreHandler
from agents.agent_10_hybrid_retrieval_fusion.app.validators.chunk_validator import ChunkValidator
from agents.agent_10_hybrid_retrieval_fusion.app.validators.rank_validator import RankValidator
from agents.agent_10_hybrid_retrieval_fusion.app.validators.tenant_validator import TenantValidator


class HybridFusionService:
    """Thread-safe, deterministic, multi-tenant RRF & Weighted RRF fusion service."""

    def __init__(self, *, cache: Optional[TenantScopedCache] = None):
        self.cache = cache or TenantScopedCache(ttl_seconds=settings.CACHE_TTL_SECONDS)

    @staticmethod
    def _build_cache_key(request: HybridFusionRequest, trusted_tenant: str) -> str:
        payload_sig = {
            "t": trusted_tenant,
            "u": request.execution_context.user_id or "",
            "r": sorted(request.execution_context.user_roles),
            "kb": sorted(request.knowledge_base_ids),
            "q": request.original_query,
            "cfg": request.fusion_config.model_dump(),
            "d": [(c.chunk_id, c.query_id, c.original_rank) for c in request.dense_results],
            "s": [(c.chunk_id, c.query_id, c.original_rank) for c in request.sparse_results],
        }
        return hashlib.sha256(json.dumps(payload_sig, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    def fuse(
        self,
        request: HybridFusionRequest,
        *,
        verified_tenant_id: Optional[str] = None,
        use_cache: bool = True,
    ) -> HybridFusionResponse:
        t0 = time.perf_counter()
        trace_id = resolve_trace_id(request.execution_context.trace_id)

        with start_otel_span(
            "agent_10.hybrid_fusion",
            attributes={"request_id": request.request_id, "tenant_id": request.tenant_id, "trace_id": trace_id},
        ):
            # 1. Input & Identity / Tenant Validation (fail-closed)
            validated_req = InputValidator.validate_request(request)
            trusted_tenant = TenantValidator.verify_request_identity(
                validated_req, verified_tenant_id=verified_tenant_id
            )
            cfg = validated_req.fusion_config.model_copy()  # Immutable snapshot

            if use_cache:
                ckey = self._build_cache_key(validated_req, trusted_tenant)
                cached = self.cache.get(ckey)
                if cached is not None:
                    metrics_recorder.record_cache_hit()
                    return cached

            # 2. Enforce per-retriever intake limits cleanly
            dense_raw = list(validated_req.dense_results[: cfg.max_dense_results])
            sparse_raw = list(validated_req.sparse_results[: cfg.max_sparse_results])

            dense_env = validated_req.dense_execution or RetrieverExecutionEnvelope(
                retriever="dense",
                execution_id=f"dexec_{uuid.uuid4().hex[:8]}",
                status="SUCCESS" if dense_raw else "NO_RESULTS",
                raw_count=len(dense_raw),
            )
            sparse_env = validated_req.sparse_execution or RetrieverExecutionEnvelope(
                retriever="sparse",
                execution_id=f"sexec_{uuid.uuid4().hex[:8]}",
                status="SUCCESS" if sparse_raw else "NO_RESULTS",
                raw_count=len(sparse_raw),
            )

            partial_results, exec_warnings = ResultCollector.evaluate_retriever_health(
                validated_req, dense_env, sparse_env, len(dense_raw), len(sparse_raw)
            )

            # 3. Validate Tenant, KB, Document & Chunk Integrity
            combined_raw = dense_raw + sparse_raw
            tenant_valid, tenant_violations = TenantValidator.validate_candidates_tenant_and_kb(
                combined_raw,
                trusted_tenant_id=trusted_tenant,
                authorized_kb_ids=validated_req.execution_context.authorized_knowledge_base_ids
                or validated_req.knowledge_base_ids,
                authorized_doc_ids=validated_req.execution_context.authorized_document_ids,
                raise_on_cross_tenant=True,
            )
            chunk_valid, malformed_errors = ChunkValidator.validate_batch(
                tenant_valid, reject_malformed=cfg.reject_malformed_records
            )

            # 4. Intra-list rank deduplication & variant enrichment
            enriched, total_lists = MultiQueryFusionService.enrich_variants(
                chunk_valid, validated_req.query_variants
            )
            rank_resolved, intra_dups = RankValidator.validate_and_resolve_list(enriched)

            # 5. Optional experimental score normalization (standard RRF uses rank_r(d) only)
            exp_norms = ScoreHandler.compute_experimental_normalized_scores(
                rank_resolved, cfg.experimental_score_normalization
            )

            # 6. Dictionary-based Tenant- & Version-Aware Deduplication
            registry, dedup_stats = DeduplicationService.deduplicate(rank_resolved)

            # 7. Compute RRF / Weighted RRF across Multi-Query lists
            scored = MultiQueryFusionService.fuse(
                registry,
                config=cfg,
                exp_norm_scores=exp_norms,
                total_query_lists=total_lists,
            )

            # 8. Build Candidates, Guarantee Subquestion Coverage & Select Top-N
            built = CandidateBuilder.build_all(registry, scored)
            final_cands, coverage_ok = RankingService.rank_and_select(built, config=cfg)

            if not final_cands:
                status_val = FusionStatus.PARTIAL_SUCCESS if partial_results else FusionStatus.NO_RESULTS
            elif partial_results:
                status_val = FusionStatus.PARTIAL_SUCCESS
            else:
                status_val = FusionStatus.SUCCESS

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            all_warnings = exec_warnings + tenant_violations + malformed_errors

            effective_w = (
                {"dense": 1.0, "sparse": 1.0}
                if cfg.algorithm.value == "rrf"
                else (
                    {"dense": 0.5, "sparse": 0.5}
                    if (cfg.dense_weight == 0.0 and cfg.sparse_weight == 0.0 and cfg.fallback_uniform_when_zero_weights)
                    else {"dense": cfg.dense_weight, "sparse": cfg.sparse_weight}
                )
            )

            response = HybridFusionResponse(
                request_id=validated_req.request_id,
                tenant_id=trusted_tenant,
                status=status_val,
                fusion_metadata=FusionMetadata(
                    algorithm=cfg.algorithm.value,
                    rrf_k=cfg.rrf_k,
                    weights=effective_w,
                    aggregation_policy=cfg.aggregation_policy.value,
                    query_count=max(len(validated_req.query_variants), len({c.query_id for c in rank_resolved})),
                    dense_result_count=len(dense_raw),
                    sparse_result_count=len(sparse_raw),
                    unique_candidates=dedup_stats["unique_candidates"],
                    duplicate_count=dedup_stats["duplicate_count"] + intra_dups,
                    returned_candidates=len(final_cands),
                    dense_only_candidates=dedup_stats["dense_only_candidates"],
                    sparse_only_candidates=dedup_stats["sparse_only_candidates"],
                    overlap_candidates=dedup_stats["overlap_candidates"],
                    rejected_invalid_records=len(malformed_errors) + len(tenant_violations),
                ),
                candidates=final_cands,
                execution_metadata=FusionExecutionMetadata(
                    partial_results=partial_results,
                    dense_status=dense_env.status,
                    sparse_status=sparse_env.status,
                    configuration_version=cfg.configuration_version,
                    fusion_latency_ms=latency_ms,
                    trace_id=trace_id,
                    subquestion_coverage_satisfied=coverage_ok,
                    warnings=all_warnings,
                ),
                error_details=malformed_errors,
            )
            validated_response = OutputValidator.validate(response)

            metrics_recorder.record(
                tenant_id=trusted_tenant,
                status=validated_response.status.value,
                algorithm=cfg.algorithm.value,
                latency_ms=latency_ms,
                dense_only=dedup_stats["dense_only_candidates"],
                sparse_only=dedup_stats["sparse_only_candidates"],
                overlap=dedup_stats["overlap_candidates"],
                duplicates=dedup_stats["duplicate_count"] + intra_dups,
                final_count=len(final_cands),
                invalid_rejected=len(malformed_errors) + len(tenant_violations),
                partial=partial_results,
            )
            log_fusion_event(
                request_id=validated_req.request_id,
                tenant_id=trusted_tenant,
                trace_id=trace_id,
                algorithm=cfg.algorithm.value,
                config_version=cfg.configuration_version,
                rrf_k=cfg.rrf_k,
                weights=effective_w,
                query_count=validated_response.fusion_metadata.query_count,
                dense_result_count=len(dense_raw),
                sparse_result_count=len(sparse_raw),
                unique_candidate_count=dedup_stats["unique_candidates"],
                duplicate_count=validated_response.fusion_metadata.duplicate_count,
                final_candidate_count=len(final_cands),
                fusion_latency_ms=latency_ms,
                partial_results=partial_results,
                failure_reasons=all_warnings,
                user_id=validated_req.execution_context.user_id or "system",
            )

            if use_cache:
                self.cache.set(ckey, validated_response)
            return validated_response
