"""End-to-End Orchestrating Cross-Encoder Reranking Service for Agent 11."""
import time
from typing import Dict, List, Optional
import uuid

from agents.agent_11_cross_encoder_reranking.app.config.reranker_config import RerankerModelSpec
from agents.agent_11_cross_encoder_reranking.app.config.settings import settings
from agents.agent_11_cross_encoder_reranking.app.exceptions import (
    Agent11Error,
    InferenceExecutionError,
    ModelUnavailableError,
)
from agents.agent_11_cross_encoder_reranking.app.infrastructure.cache_manager import RerankCacheManager
from agents.agent_11_cross_encoder_reranking.app.infrastructure.circuit_breaker import (
    CircuitBreakerOpenError,
    RerankerCircuitBreaker,
)
from agents.agent_11_cross_encoder_reranking.app.infrastructure.inference_batcher import (
    BatchInferenceResult,
    InferenceBatcher,
)
from agents.agent_11_cross_encoder_reranking.app.infrastructure.model_loader import ModelLoader
from agents.agent_11_cross_encoder_reranking.app.infrastructure.retry_manager import RetryManager
from agents.agent_11_cross_encoder_reranking.app.models.model_registry import ModelRegistry
from agents.agent_11_cross_encoder_reranking.app.monitoring.logger import log_rerank_audit
from agents.agent_11_cross_encoder_reranking.app.monitoring.metrics import metrics_recorder
from agents.agent_11_cross_encoder_reranking.app.monitoring.tracing import resolve_trace_id, start_otel_span
from agents.agent_11_cross_encoder_reranking.app.schemas.input_schema import RerankRequest
from agents.agent_11_cross_encoder_reranking.app.schemas.output_schema import (
    AgentStatus,
    RerankModelSummary,
    RerankResponse,
    RerankStatistics,
    RerankingOutcomeStatus,
)
from agents.agent_11_cross_encoder_reranking.app.services.candidate_preprocessor import (
    CandidatePreprocessor,
    PreparedCandidate,
)
from agents.agent_11_cross_encoder_reranking.app.services.candidate_validator import CandidateValidator
from agents.agent_11_cross_encoder_reranking.app.services.context_enricher import ContextEnricher
from agents.agent_11_cross_encoder_reranking.app.services.diversity_selector import DiversitySelector
from agents.agent_11_cross_encoder_reranking.app.services.provenance_service import ProvenanceService
from agents.agent_11_cross_encoder_reranking.app.services.query_pair_builder import (
    QueryDocumentPair,
    QueryPairBuilder,
    TokenLengthManager,
)
from agents.agent_11_cross_encoder_reranking.app.services.ranking_service import (
    RankingService,
    ScoredCandidate,
)
from agents.agent_11_cross_encoder_reranking.app.services.score_processor import ScoreProcessor
from agents.agent_11_cross_encoder_reranking.app.services.threshold_service import ThresholdService
from agents.agent_11_cross_encoder_reranking.app.services.top_n_selector import TopNSelector


class RerankerService:
    """Coordinates validation, pair preparation, cached/batched inference, fallback & provenance."""

    def __init__(
        self,
        *,
        registry: Optional[ModelRegistry] = None,
        model_loader: Optional[ModelLoader] = None,
        batcher: Optional[InferenceBatcher] = None,
        cache: Optional[RerankCacheManager] = None,
        circuit_breaker: Optional[RerankerCircuitBreaker] = None,
    ):
        self.registry = registry or ModelRegistry()
        self.model_loader = model_loader or ModelLoader()
        self.batcher = batcher or InferenceBatcher(concurrency_limit=settings.CONCURRENCY_LIMIT)
        self.cache = cache or RerankCacheManager(ttl_seconds=settings.CACHE_TTL_SECONDS)
        self.circuit_breaker = circuit_breaker or RerankerCircuitBreaker(
            failure_threshold=settings.CIRCUIT_BREAKER_THRESHOLD,
            recovery_timeout_seconds=settings.CIRCUIT_BREAKER_RESET_SECONDS,
        )

    @staticmethod
    def _model_summary(spec: RerankerModelSpec, device: str = "cpu") -> RerankModelSummary:
        return RerankModelSummary(
            model_id=spec.model_id,
            model_name=spec.model_name,
            model_revision=spec.model_revision,
            tokenizer_revision=spec.tokenizer_revision,
            device=device,
            config_version=spec.config_version,
        )

    def rerank(
        self,
        request: RerankRequest,
        *,
        verified_tenant_id: Optional[str] = None,
    ) -> RerankResponse:
        t0 = time.perf_counter()
        trace_id = resolve_trace_id(request.trace_id)

        with start_otel_span(
            "agent_11.cross_encoder_rerank",
            attributes={"request_id": request.request_id, "tenant_id": request.tenant_id, "trace_id": trace_id},
        ):
            # 1. Input & Security Validation
            valid_cands, val_warnings = CandidateValidator.validate_request(
                request, verified_tenant_id=verified_tenant_id
            )
            spec = self.registry.get_spec(request.config.model_id)

            # 2. Deduplication & Preparation
            prepared = CandidatePreprocessor.deduplicate_and_prepare(valid_cands)

            # Handle empty candidate set safely
            if not prepared:
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return RerankResponse(
                    request_id=request.request_id,
                    tenant_id=request.tenant_id,
                    trace_id=trace_id,
                    status=AgentStatus.EMPTY,
                    reranking_status=RerankingOutcomeStatus.EMPTY_INPUT,
                    model=self._model_summary(spec),
                    statistics=RerankStatistics(
                        input_count=len(request.candidates),
                        valid_count=len(valid_cands),
                        deduplicated_count=0,
                        latency_ms=lat_ms,
                    ),
                    warnings=val_warnings,
                )

            # Handle disabled mode cleanly returning original Agent 10 fusion order
            if not request.config.enabled:
                no_op_items = [
                    ScoredCandidate(
                        prepared=p,
                        raw_score=None,
                        normalized_score=None,
                        score_computed=False,
                        truncated=False,
                        query_tokens=0,
                        doc_tokens=0,
                        reranker_rank=idx,
                    )
                    for idx, p in enumerate(prepared, start=1)
                ]
                selected = TopNSelector.select(no_op_items, top_n=request.config.top_n)
                outputs = ProvenanceService.build_outputs(selected, spec=spec)
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return RerankResponse(
                    request_id=request.request_id,
                    tenant_id=request.tenant_id,
                    trace_id=trace_id,
                    status=AgentStatus.SKIPPED,
                    reranking_status=RerankingOutcomeStatus.SKIPPED_DISABLED,
                    model=self._model_summary(spec),
                    statistics=RerankStatistics(
                        input_count=len(request.candidates),
                        valid_count=len(valid_cands),
                        deduplicated_count=len(prepared),
                        selected_count=len(outputs),
                        latency_ms=lat_ms,
                    ),
                    results=outputs,
                    warnings=val_warnings + ["Reranking disabled; preserved Agent 10 fusion ordering."],
                )

            # 3. Context Enrichment & Token-Bounded Pairing
            enriched = ContextEnricher.enrich(
                prepared, enabled=request.config.context_enrichment_enabled
            )

            # Attempt model resolution + cached prediction lookup + batched inference + graceful fallback
            warnings = list(val_warnings)
            errors: List[str] = []
            active_spec = spec
            device_name = "cpu"
            fallback_used = False
            secondary_used = False
            inf_latency_ms = 0.0
            batch_count = 0
            cache_hits = 0

            # Build initial pairs using local/fallback tokenizer (swapped to model tokenizer if loaded)
            tok_mgr = TokenLengthManager(max_seq_length=active_spec.max_seq_length)
            pairs = QueryPairBuilder.build_pairs(
                original_query=request.original_query,
                prepared_candidates=enriched,
                token_manager=tok_mgr,
                subqueries=request.subqueries,
            )

            raw_scores: Dict[str, Optional[float]] = {}
            failed_ids: set[str] = set()
            uncached_pairs: List[QueryDocumentPair] = []

            if request.config.use_cache:
                for pr, pc in zip(pairs, enriched):
                    chash = str((pc.candidate.metadata or {}).get("content_hash") or hash(pc.original_text))
                    ck = RerankCacheManager.build_key(
                        tenant_id=request.tenant_id,
                        original_query=request.original_query,
                        chunk_id=pr.chunk_id,
                        content_hash=chash,
                        model_id=active_spec.model_id,
                        model_revision=active_spec.model_revision,
                        tokenizer_revision=active_spec.tokenizer_revision,
                        config_version=active_spec.config_version,
                    )
                    hit = self.cache.get(ck)
                    if hit is not None:
                        raw_scores[pr.chunk_id] = float(hit)
                        cache_hits += 1
                    else:
                        uncached_pairs.append(pr)
            else:
                uncached_pairs = list(pairs)

            if uncached_pairs:
                inf_t0 = time.perf_counter()
                batch_res, active_spec, device_name, inf_err, secondary_used = self._run_inference_with_resilience(
                    spec=active_spec,
                    uncached_pairs=uncached_pairs,
                    batch_size=request.config.batch_size,
                    timeout_seconds=request.config.timeout_seconds,
                    fallback_enabled=request.config.fallback_enabled,
                )
                inf_latency_ms = (time.perf_counter() - inf_t0) * 1000.0
                if batch_res is not None:
                    raw_scores.update(batch_res.scores_by_chunk)
                    failed_ids.update(batch_res.failed_chunk_ids)
                    batch_count = batch_res.batch_count
                    errors.extend(batch_res.errors)

                    # Cache ONLY validated successful scores
                    if request.config.use_cache:
                        pc_by_id = {p.candidate.chunk_id: p for p in enriched}
                        for cid, sc_val in batch_res.scores_by_chunk.items():
                            pc = pc_by_id.get(cid)
                            if pc is None:
                                continue
                            chash = str((pc.candidate.metadata or {}).get("content_hash") or hash(pc.original_text))
                            ck = RerankCacheManager.build_key(
                                tenant_id=request.tenant_id,
                                original_query=request.original_query,
                                chunk_id=cid,
                                content_hash=chash,
                                model_id=active_spec.model_id,
                                model_revision=active_spec.model_revision,
                                tokenizer_revision=active_spec.tokenizer_revision,
                                config_version=active_spec.config_version,
                            )
                            self.cache.set(ck, sc_val)
                else:
                    fallback_used = True
                    errors.append(inf_err or "Cross-Encoder inference unavailable.")
                    if not request.config.fallback_enabled:
                        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        return RerankResponse(
                            request_id=request.request_id,
                            tenant_id=request.tenant_id,
                            trace_id=trace_id,
                            status=AgentStatus.FAILED,
                            reranking_status=RerankingOutcomeStatus.FAILED,
                            model=self._model_summary(active_spec, device_name),
                            statistics=RerankStatistics(
                                input_count=len(request.candidates),
                                valid_count=len(valid_cands),
                                deduplicated_count=len(prepared),
                                cache_hits=cache_hits,
                                inference_latency_ms=round(inf_latency_ms, 2),
                                latency_ms=lat_ms,
                                fallback_used=False,
                            ),
                            warnings=warnings,
                            errors=errors,
                        )

            # 4. Score Processing & Candidate Construction (NEVER fabricate failed scores!)
            pair_by_id = {p.chunk_id: p for p in pairs}
            scored_items: List[ScoredCandidate] = []
            for pc in enriched:
                cid = pc.candidate.chunk_id
                pr = pair_by_id[cid]
                raw_val = raw_scores.get(cid)
                raw_proc, norm_proc = ScoreProcessor.process(raw_val, apply_sigmoid=active_spec.apply_sigmoid)
                scored_items.append(
                    ScoredCandidate(
                        prepared=pc,
                        raw_score=raw_proc,
                        normalized_score=norm_proc,
                        score_computed=(raw_proc is not None and cid not in failed_ids),
                        truncated=pr.truncated,
                        query_tokens=pr.query_tokens,
                        doc_tokens=pr.doc_tokens,
                    )
                )

            reranked_count = sum(1 for s in scored_items if s.score_computed)

            # 5. Ranking -> Thresholding -> Diversity -> Top-N -> Provenance
            ranked = RankingService.rank(scored_items, fallback_to_fusion_order=fallback_used)

            filtered_count = 0
            all_below = False
            if not fallback_used and reranked_count > 0:
                ranked, filtered_count, all_below, th_warn = ThresholdService.apply_threshold(
                    ranked,
                    spec=active_spec,
                    policy=request.config.threshold_policy,
                    explicit_raw_threshold=request.config.threshold,
                    explicit_norm_threshold=request.config.normalized_threshold,
                    query_type=request.query_type,
                )
                warnings.extend(th_warn)

            diversified = DiversitySelector.select(
                ranked,
                enabled=request.config.diversity_enabled,
                max_per_document=request.config.diversity_max_per_doc,
                mmr_lambda=request.config.diversity_mmr_lambda,
                top_n=request.config.top_n,
            )
            selected = TopNSelector.select(diversified, top_n=request.config.top_n)
            outputs = ProvenanceService.build_outputs(selected, spec=active_spec)

            # Determine explicit final status & reranking_status
            if fallback_used:
                final_status = AgentStatus.DEGRADED
                outcome = RerankingOutcomeStatus.FALLBACK_TO_FUSION
                warnings.append("Degraded fallback active: returning un-reranked Agent 10 fusion order.")
            elif failed_ids and reranked_count > 0:
                final_status = AgentStatus.PARTIAL_SUCCESS
                outcome = RerankingOutcomeStatus.PARTIAL
            elif all_below:
                final_status = AgentStatus.DEGRADED if outputs else AgentStatus.EMPTY
                outcome = RerankingOutcomeStatus.ALL_BELOW_THRESHOLD
            elif secondary_used:
                final_status = AgentStatus.DEGRADED
                outcome = RerankingOutcomeStatus.FALLBACK_SECONDARY_MODEL
            else:
                final_status = AgentStatus.SUCCESS
                outcome = RerankingOutcomeStatus.COMPLETED

            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            stats = RerankStatistics(
                input_count=len(request.candidates),
                valid_count=len(valid_cands),
                deduplicated_count=len(prepared),
                reranked_count=reranked_count,
                filtered_count=filtered_count,
                selected_count=len(outputs),
                batch_count=batch_count,
                cache_hits=cache_hits,
                inference_latency_ms=round(inf_latency_ms, 2),
                latency_ms=total_ms,
                fallback_used=fallback_used,
            )
            metrics_recorder.record(
                tenant_id=request.tenant_id,
                status=final_status.value,
                model_id=active_spec.model_id,
                inference_ms=inf_latency_ms,
                total_ms=total_ms,
                reranked_count=reranked_count,
                filtered_count=filtered_count,
                selected_count=len(outputs),
                cache_hits=cache_hits,
                fallback_used=fallback_used,
            )
            log_rerank_audit(
                request_id=request.request_id,
                tenant_id=request.tenant_id,
                agent_id="agent_11_cross_encoder_reranking",
                candidate_count=len(request.candidates),
                valid_candidate_count=len(valid_cands),
                deduplicated_count=len(prepared),
                model_id=active_spec.model_id,
                model_revision=active_spec.model_revision,
                batch_count=batch_count,
                inference_latency_ms=inf_latency_ms,
                reranking_latency_ms=total_ms,
                threshold_filtered_count=filtered_count,
                selected_count=len(outputs),
                fallback_used=fallback_used,
                error_code=errors[0] if errors else None,
                final_status=final_status.value,
            )

            return RerankResponse(
                request_id=request.request_id,
                tenant_id=request.tenant_id,
                trace_id=trace_id,
                status=final_status,
                reranking_status=outcome,
                model=self._model_summary(active_spec, device_name),
                statistics=stats,
                results=outputs,
                warnings=warnings,
                errors=errors,
            )

    def _run_inference_with_resilience(
        self,
        *,
        spec: RerankerModelSpec,
        uncached_pairs: List[QueryDocumentPair],
        batch_size: int,
        timeout_seconds: float,
        fallback_enabled: bool,
    ):
        """Runs circuit-breaker + retry protected inference with optional secondary model fallback."""
        deadline = time.monotonic() + timeout_seconds

        def _invoke(target_spec: RerankerModelSpec):
            runner = self.model_loader.get_or_load(target_spec)
            tok = runner.get_tokenizer()
            if tok is not None:
                # Re-verify token boundaries cleanly if actual model tokenizer is present
                tm = TokenLengthManager(tokenizer=tok, max_seq_length=target_spec.max_seq_length)
                adj_pairs = [
                    QueryDocumentPair(
                        chunk_id=p.chunk_id,
                        document_id=p.document_id,
                        tenant_id=p.tenant_id,
                        query=tm.enforce_pair_budget(query=p.query, doc_text=p.document_text)[0],
                        document_text=tm.enforce_pair_budget(query=p.query, doc_text=p.document_text)[1],
                        query_tokens=p.query_tokens,
                        doc_tokens=p.doc_tokens,
                        truncated=p.truncated,
                    )
                    for p in uncached_pairs
                ]
            else:
                adj_pairs = uncached_pairs

            info = runner.get_model_info()
            res = RetryManager.run_with_retry(
                lambda: self.batcher.execute_batches(
                    reranker=runner,
                    pairs=adj_pairs,
                    batch_size=batch_size,
                    timeout_seconds=max(0.1, deadline - time.monotonic()),
                ),
                max_retries=settings.MAX_RETRIES,
                backoff_base=settings.RETRY_BACKOFF_BASE,
                deadline_monotonic=deadline,
                retryable_exceptions=(InferenceExecutionError,),
            )
            return res, info.device

        if not self.circuit_breaker.allow_request():
            return None, spec, "cpu", "Circuit breaker OPEN for primary Cross-Encoder.", False

        try:
            res, dev = _invoke(spec)
            self.circuit_breaker.record_success()
            return res, spec, dev, None, False
        except (ModelUnavailableError, InferenceExecutionError, Agent11Error) as primary_exc:
            self.circuit_breaker.record_failure()
            # Optional secondary model fallback when configured & different
            sec_id = settings.SECONDARY_MODEL_ID
            if fallback_enabled and sec_id and sec_id != spec.model_id:
                try:
                    sec_spec = self.registry.get_spec(sec_id)
                    res2, dev2 = _invoke(sec_spec)
                    return res2, sec_spec, dev2, None, True
                except Exception as sec_exc:
                    return (
                        None,
                        spec,
                        "cpu",
                        f"Primary ({primary_exc.message}) and secondary ({sec_exc}) inference failed.",
                        False,
                    )
            return None, spec, "cpu", primary_exc.message, False
        except CircuitBreakerOpenError as exc:
            return None, spec, "cpu", str(exc), False
