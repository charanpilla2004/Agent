"""Primary Agent 7 Orchestration Service: Analysis -> Routing -> Transformation -> Validation -> Budget -> Plan."""
import time
from typing import Any, List, Optional
from sqlalchemy.orm import Session

from agents.agent_07_query_transformation_decomposition.app.analyzers.ambiguity_detector import AmbiguityDetector
from agents.agent_07_query_transformation_decomposition.app.analyzers.complexity_analyzer import ComplexityAnalyzer
from agents.agent_07_query_transformation_decomposition.app.analyzers.entity_extractor import QueryEntityExtractor
from agents.agent_07_query_transformation_decomposition.app.analyzers.intent_analyzer import IntentAnalyzer
from agents.agent_07_query_transformation_decomposition.app.analyzers.keyword_extractor import QueryKeywordExtractor
from agents.agent_07_query_transformation_decomposition.app.core.config import settings
from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    LifecycleStatus,
    TechniqueState,
    TransformationMethod,
    TransformedQueryType,
)
from agents.agent_07_query_transformation_decomposition.app.monitoring.metrics import (
    AGENT7_DECOMPOSITION_TOTAL,
    AGENT7_FALLBACK_TOTAL,
    AGENT7_MULTI_HOP_TOTAL,
    AGENT7_QUERIES_GENERATED_TOTAL,
    AGENT7_REQUESTS_TOTAL,
    AGENT7_TRANSFORMATION_LATENCY_SECONDS,
    AGENT7_VALIDATION_FAILURES_TOTAL,
)
from agents.agent_07_query_transformation_decomposition.app.monitoring.tracing import (
    hash_identifier,
    logger,
    trace_agent7_stage,
)
from agents.agent_07_query_transformation_decomposition.app.planners.multi_hop_planner import MultiHopPlanner
from agents.agent_07_query_transformation_decomposition.app.planners.query_budget_manager import QueryBudgetManager
from agents.agent_07_query_transformation_decomposition.app.planners.strategy_router import TransformationStrategyRouter
from agents.agent_07_query_transformation_decomposition.app.repositories.query_history_repository import (
    QueryHistoryRepository,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import Agent7TransformRequest
from agents.agent_07_query_transformation_decomposition.app.schemas.output_schema import Agent7Response
from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    ExtractedEntityItem,
    QueryAnalysisBundle,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_plan_schema import (
    MultiHopPlan,
    PreservedConstraints,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    HyDEPassageRecord,
    QueryValidationDetail,
    TransformedQueryRecord,
)
from agents.agent_07_query_transformation_decomposition.app.services.conversation_context_service import (
    ConversationContextService,
)
from agents.agent_07_query_transformation_decomposition.app.services.llm_service import Agent7LLMService
from agents.agent_07_query_transformation_decomposition.app.services.query_plan_service import QueryPlanService
from agents.agent_07_query_transformation_decomposition.app.transformers.followup_resolver import FollowUpResolver
from agents.agent_07_query_transformation_decomposition.app.transformers.hyde_generator import HyDEGenerator
from agents.agent_07_query_transformation_decomposition.app.transformers.multi_query_generator import MultiQueryGenerator
from agents.agent_07_query_transformation_decomposition.app.transformers.query_decomposer import QuestionDecomposer
from agents.agent_07_query_transformation_decomposition.app.transformers.query_expander import QueryExpander
from agents.agent_07_query_transformation_decomposition.app.transformers.query_rewriter import QueryRewriter
from agents.agent_07_query_transformation_decomposition.app.utils.query_id_generator import QueryIdGenerator
from agents.agent_07_query_transformation_decomposition.app.validators.constraint_validator import ConstraintValidator
from agents.agent_07_query_transformation_decomposition.app.validators.coverage_validator import CoverageValidator
from agents.agent_07_query_transformation_decomposition.app.validators.deduplication import QueryDeduplicator
from agents.agent_07_query_transformation_decomposition.app.validators.entity_validator import EntityValidator
from agents.agent_07_query_transformation_decomposition.app.validators.intent_validator import IntentValidator
from agents.agent_07_query_transformation_decomposition.app.validators.semantic_validator import SemanticValidator


class TransformationService:
    """Executes conditional, metadata-driven query analysis, transformation, validation & planning."""

    def __init__(
        self,
        *,
        db_session: Optional[Session] = None,
        llm_service: Optional[Agent7LLMService] = None,
        embedder: Optional[Any] = None,
    ):
        self.db_session = db_session
        self.llm = llm_service or Agent7LLMService()
        self.context_svc = ConversationContextService(db_session=db_session)
        self.entity_extractor = QueryEntityExtractor()
        self.intent_analyzer = IntentAnalyzer(llm_service=self.llm)
        self.followup_resolver = FollowUpResolver(llm_service=self.llm)
        self.rewriter = QueryRewriter(llm_service=self.llm)
        self.expander = QueryExpander(llm_service=self.llm)
        self.multi_query_gen = MultiQueryGenerator(llm_service=self.llm)
        self.hyde_gen = HyDEGenerator(llm_service=self.llm, embedder=embedder)
        self.decomposer = QuestionDecomposer(llm_service=self.llm)
        self.multi_hop_planner = MultiHopPlanner(llm_service=self.llm)

    def transform(
        self,
        request: Agent7TransformRequest,
        *,
        verified_tenant_id: Optional[str] = None,
        verified_user_id: Optional[str] = None,
        verify_db_ownership: bool = False,
    ) -> Agent7Response:
        t0 = time.perf_counter()
        errors: List[str] = []

        with trace_agent7_stage("transform", {"tenant_id": request.tenant_id, "request_id": request.request_id}):
            # 1. Authorized Context Validation & Hydration (fail closed on unauthorized tenant/user)
            auth_context = self.context_svc.get_authorized_context(
                request,
                verified_tenant_id=verified_tenant_id,
                verified_user_id=verified_user_id,
                verify_db_ownership=verify_db_ownership,
            )

            # 2. Query Analysis & Follow-Up Resolution
            orig_id = QueryIdGenerator.original_id(request.request_id)
            followup_res = self.followup_resolver.resolve(
                original_query=request.original_query,
                context=auth_context,
            )
            base_query = followup_res.resolved_query or request.original_query

            entities = self.entity_extractor.extract(
                base_query,
                custom_patterns=request.custom_entity_patterns or None,
            )
            keywords = QueryKeywordExtractor.extract(base_query)
            intent_res = self.intent_analyzer.analyze(
                base_query,
                upstream_intent_hint=request.classification_metadata.intent,
            )
            ambiguity_res = AmbiguityDetector.detect(
                query=request.original_query,
                entities=entities,
                conversation_context=auth_context,
            )
            complexity_res = ComplexityAnalyzer.analyze(
                query=base_query,
                intent_res=intent_res,
                ambiguity_res=ambiguity_res,
                entities=entities,
                has_context_dependency=followup_res.was_follow_up,
                classification_metadata=request.classification_metadata,
            )
            analysis_bundle = QueryAnalysisBundle(
                intent=intent_res,
                complexity=complexity_res,
                ambiguity=ambiguity_res,
                entities=entities,
                keywords=keywords,
            )
            constraints = ConstraintValidator.extract_constraints(base_query, entities)

            # 3. Metadata-Driven Strategy Routing
            strategy = TransformationStrategyRouter.route(
                request=request,
                analysis=analysis_bundle,
                followup=followup_res,
            )

            # 4. Seed immutable Original Query (+ Follow-up resolved query when applicable)
            generated: List[TransformedQueryRecord] = [
                TransformedQueryRecord(
                    query_id=orig_id,
                    original_query_id=orig_id,
                    parent_query_id=orig_id,
                    query_text=request.original_query,
                    transformation_method=TransformationMethod.ORIGINAL,
                    query_type=TransformedQueryType.ORIGINAL,
                    retrieval_enabled=True,
                    priority=1,
                    validation_status=LifecycleStatus.VALIDATED,
                    execution_status=LifecycleStatus.SELECTED,
                    validation_detail=QueryValidationDetail(),
                    prompt_version=settings.PROMPT_VERSION,
                )
            ]
            AGENT7_QUERIES_GENERATED_TOTAL.labels(method="original").inc()

            active_parent_id = orig_id
            if followup_res.was_follow_up and followup_res.resolved_query != request.original_query:
                fu_id = QueryIdGenerator.next_id(request.request_id, "FU", 1, followup_res.resolved_query)
                generated.append(
                    TransformedQueryRecord(
                        query_id=fu_id,
                        original_query_id=orig_id,
                        parent_query_id=orig_id,
                        query_text=followup_res.resolved_query,
                        transformation_method=TransformationMethod.FOLLOWUP_RESOLVED,
                        query_type=TransformedQueryType.HYBRID,
                        retrieval_enabled=True,
                        priority=1,
                        validation_status=LifecycleStatus.GENERATED,
                        execution_status=LifecycleStatus.GENERATED,
                        prompt_version=settings.PROMPT_VERSION,
                    )
                )
                AGENT7_QUERIES_GENERATED_TOTAL.labels(method="followup_resolved").inc()
                active_parent_id = fu_id

            # 5. Conditional Execution of Selected Transformations
            domain_val = request.classification_metadata.domain

            if strategy.rewriting.state == TechniqueState.ENABLED:
                rw_rec = self.rewriter.rewrite(
                    request_id=request.request_id,
                    parent_query_id=active_parent_id,
                    original_query_id=orig_id,
                    resolved_query=base_query,
                    domain=domain_val,
                )
                if rw_rec is not None:
                    generated.append(rw_rec)
                    strategy.rewriting.state = TechniqueState.EXECUTED
                    AGENT7_QUERIES_GENERATED_TOTAL.labels(method="rewritten").inc()
                else:
                    strategy.rewriting.state = TechniqueState.SKIPPED

            if strategy.expansion.state == TechniqueState.ENABLED:
                ex_rec = self.expander.expand(
                    request_id=request.request_id,
                    parent_query_id=active_parent_id,
                    original_query_id=orig_id,
                    query_text=base_query,
                    domain=domain_val,
                )
                if ex_rec is not None:
                    generated.append(ex_rec)
                    strategy.expansion.state = TechniqueState.EXECUTED
                    AGENT7_QUERIES_GENERATED_TOTAL.labels(method="expanded").inc()
                else:
                    strategy.expansion.state = TechniqueState.SKIPPED

            multi_hop_plan = MultiHopPlan(required=False, dag_valid=True)
            if strategy.multi_hop.state == TechniqueState.REQUIRED:
                AGENT7_MULTI_HOP_TOTAL.inc()
                multi_hop_plan, hop_recs = self.multi_hop_planner.plan(
                    request_id=request.request_id,
                    parent_query_id=active_parent_id,
                    original_query_id=orig_id,
                    query_text=base_query,
                    entities=entities,
                    max_hops=request.transformation_config.max_hops,
                )
                if hop_recs:
                    generated.extend(hop_recs)
                    strategy.multi_hop.state = TechniqueState.EXECUTED
                    for _ in hop_recs:
                        AGENT7_QUERIES_GENERATED_TOTAL.labels(method="multi_hop").inc()
                else:
                    strategy.multi_hop.state = TechniqueState.SKIPPED
                    if multi_hop_plan.errors:
                        errors.extend(multi_hop_plan.errors)

            if strategy.decomposition.state == TechniqueState.REQUIRED:
                AGENT7_DECOMPOSITION_TOTAL.inc()
                dec_recs = self.decomposer.decompose(
                    request_id=request.request_id,
                    parent_query_id=active_parent_id,
                    original_query_id=orig_id,
                    query_text=base_query,
                    max_subquestions=request.transformation_config.max_subquestions,
                )
                if dec_recs:
                    generated.extend(dec_recs)
                    strategy.decomposition.state = TechniqueState.EXECUTED
                    for _ in dec_recs:
                        AGENT7_QUERIES_GENERATED_TOTAL.labels(method="decomposed").inc()
                else:
                    strategy.decomposition.state = TechniqueState.SKIPPED

            if strategy.multi_query.state in {TechniqueState.REQUIRED, TechniqueState.ELIGIBLE, TechniqueState.ENABLED}:
                mq_cap = min(
                    request.transformation_config.max_generated_queries,
                    QueryBudgetManager.max_additional_variants_for_tier(
                        complexity_res.level, request.transformation_config
                    ),
                )
                mq_recs = self.multi_query_gen.generate(
                    request_id=request.request_id,
                    parent_query_id=active_parent_id,
                    original_query_id=orig_id,
                    query_text=base_query,
                    keywords=keywords,
                    max_variants=max(1, mq_cap),
                    domain=domain_val,
                )
                if mq_recs:
                    generated.extend(mq_recs)
                    strategy.multi_query.state = TechniqueState.EXECUTED
                    strategy.rag_fusion_prep.state = TechniqueState.EXECUTED
                    for _ in mq_recs:
                        AGENT7_QUERIES_GENERATED_TOTAL.labels(method="multi_query").inc()
                else:
                    strategy.multi_query.state = TechniqueState.SKIPPED

            hyde_passages: List[HyDEPassageRecord] = []
            embedding_calls = 0
            if strategy.hyde.state == TechniqueState.ELIGIBLE:
                hyde_passages, embedding_calls = self.hyde_gen.generate(
                    request_id=request.request_id,
                    parent_query_id=active_parent_id,
                    original_query_id=orig_id,
                    query_text=base_query,
                    domain=domain_val,
                    max_passages=request.transformation_config.max_hyde_passages,
                )
                if hyde_passages:
                    strategy.hyde.state = TechniqueState.EXECUTED
                else:
                    strategy.hyde.state = TechniqueState.SKIPPED
                    errors.append("HyDE embedding skipped/failed; falling back to query retrieval.")
                    AGENT7_FALLBACK_TOTAL.labels(reason="hyde_fallback").inc()

            # 6. Query Validation (Intent, Entities, Constraints, Semantic Drift) with Retry & Discard
            validated_queries = self._validate_and_retry(
                queries=generated,
                base_query=base_query,
                intent_res=intent_res,
                entities=entities,
                constraints=constraints,
                max_retries=request.transformation_config.max_retries,
                errors=errors,
            )

            # 7. Type-aware Deduplication & Coverage Check
            deduped_queries, dups_removed = QueryDeduplicator.deduplicate(validated_queries)
            coverage_ok, coverage_msgs = CoverageValidator.validate(
                queries=deduped_queries,
                entities=entities,
                keywords=keywords,
            )
            if not coverage_ok:
                errors.extend(coverage_msgs)

            # 8. Enforce Query Budget (Original query always protected)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            budgeted_queries, budget_report = QueryBudgetManager.enforce(
                queries=deduped_queries,
                complexity=complexity_res.level,
                cfg=request.transformation_config,
                llm_input_tokens=self.llm.total_input_tokens,
                llm_output_tokens=self.llm.total_output_tokens,
                embedding_calls=embedding_calls,
                execution_time_ms=elapsed_ms,
            )

            # 9. Lineage Graph & Execution Plan Assembly
            relationships = QueryPlanService.build_relationships(budgeted_queries, hyde_passages)
            exec_plan, deps_map = QueryPlanService.build_execution_plan(
                request=request,
                strategy=strategy,
                queries=budgeted_queries,
                hyde_passages=hyde_passages,
                multi_hop_plan=multi_hop_plan,
                coverage_verified=coverage_ok,
                duplicates_removed=dups_removed,
            )

            final_status = "COMPLETED"
            if followup_res.clarification_needed or (
                ambiguity_res.is_ambiguous and ambiguity_res.ambiguity_level == "high"
            ):
                final_status = "NEEDS_CLARIFICATION"
            elif errors and not any(q.retrieval_enabled for q in budgeted_queries):
                final_status = "FAILED"
            elif errors:
                final_status = "COMPLETED"

            response = Agent7Response(
                request_id=request.request_id,
                tenant_id=request.tenant_id,
                user_id=request.user_id,
                conversation_id=request.conversation_id,
                original_query=request.original_query,
                resolved_query=base_query,
                followup_resolution=followup_res,
                query_analysis=analysis_bundle,
                entities=entities,
                keywords=keywords,
                execution_plan=exec_plan,
                queries=budgeted_queries,
                hyde_passages=hyde_passages,
                query_relationships=relationships,
                dependencies=deps_map,
                constraints=constraints,
                budget=budget_report,
                status=final_status,
                errors=errors,
                processing_metadata={
                    "agent": "Agent 7",
                    "prompt_version": settings.PROMPT_VERSION,
                    "llm_model": self.llm.model_name if self.llm.is_available else "deterministic",
                    "embedding_model": settings.EMBEDDING_MODEL,
                    "trace_id": request.trace_id,
                },
            )

            # 10. Metrics & DB Lineage Persistence
            AGENT7_REQUESTS_TOTAL.labels(status=final_status, complexity=complexity_res.level.value).inc()
            AGENT7_TRANSFORMATION_LATENCY_SECONDS.labels(stage="total").observe(elapsed_ms / 1000.0)
            logger.info(
                "Agent 7 transform completed request_id=%s tenant_id=%s user_hash=%s complexity=%s "
                "queries=%d hyde=%d status=%s duration_ms=%.2f",
                request.request_id,
                request.tenant_id,
                hash_identifier(request.user_id),
                complexity_res.level.value,
                budget_report.selected_query_count,
                len(hyde_passages),
                final_status,
                elapsed_ms,
            )

            if self.db_session is not None:
                try:
                    QueryHistoryRepository(self.db_session).save_transformation(response)
                except Exception as db_exc:
                    errors.append(f"History persistence skipped: {db_exc}")
                    logger.warning("Agent 7 DB lineage persistence error: %s", db_exc)

            return response

    def _validate_and_retry(
        self,
        *,
        queries: List[TransformedQueryRecord],
        base_query: str,
        intent_res: Any,
        entities: List[ExtractedEntityItem],
        constraints: PreservedConstraints,
        max_retries: int,
        errors: List[str],
    ) -> List[TransformedQueryRecord]:
        validated: List[TransformedQueryRecord] = []

        for q in queries:
            if q.transformation_method == TransformationMethod.ORIGINAL:
                validated.append(
                    q.model_copy(
                        update={
                            "validation_status": LifecycleStatus.VALIDATED,
                            "validation_detail": QueryValidationDetail(passed=True),
                        }
                    )
                )
                continue

            is_atomic = q.transformation_method in {
                TransformationMethod.DECOMPOSED,
                TransformationMethod.MULTI_HOP,
            }
            candidate = q
            retries_done = 0

            while True:
                ok_int, r_int = IntentValidator.validate(
                    transformed_text=candidate.query_text,
                    method=candidate.transformation_method,
                    original_intent=intent_res,
                )
                ok_ent, r_ent = EntityValidator.validate(
                    transformed_text=candidate.query_text,
                    entities=entities,
                    is_atomic_subquery=is_atomic,
                )
                ok_con, r_con = ConstraintValidator.validate_single(
                    transformed_text=candidate.query_text,
                    constraints=constraints,
                    is_atomic_subquery=is_atomic,
                )
                ok_sem, sim, r_sem = SemanticValidator.validate(
                    base_query=base_query,
                    transformed_text=candidate.query_text,
                    is_atomic_subquery=is_atomic,
                )

                all_ok = ok_int and ok_ent and ok_con and ok_sem
                reasons = r_int + r_ent + r_con + r_sem

                if all_ok:
                    validated.append(
                        candidate.model_copy(
                            update={
                                "validation_status": LifecycleStatus.VALIDATED,
                                "validation_detail": QueryValidationDetail(
                                    intent_preserved=True,
                                    entities_preserved=True,
                                    constraints_preserved=True,
                                    semantic_similarity=sim,
                                    semantic_drift_detected=False,
                                    passed=True,
                                    retries_attempted=retries_done,
                                ),
                            }
                        )
                    )
                    break

                if retries_done < max_retries:
                    retries_done += 1
                    repaired = self._attempt_repair(candidate.query_text, constraints)
                    if repaired != candidate.query_text:
                        candidate = candidate.model_copy(update={"query_text": repaired})
                        continue

                # Failed after retry -> discard from retrieval execution & log
                for rsn in reasons:
                    AGENT7_VALIDATION_FAILURES_TOTAL.labels(reason="constraint_or_drift").inc()
                errors.append(f"Discarded invalid query '{candidate.query_id}': {'; '.join(reasons)}")
                validated.append(
                    candidate.model_copy(
                        update={
                            "retrieval_enabled": False,
                            "validation_status": LifecycleStatus.FAILED,
                            "execution_status": LifecycleStatus.FAILED,
                            "validation_detail": QueryValidationDetail(
                                intent_preserved=ok_int,
                                entities_preserved=ok_ent,
                                constraints_preserved=ok_con,
                                semantic_similarity=sim,
                                semantic_drift_detected=not ok_sem,
                                passed=False,
                                failure_reasons=reasons,
                                retries_attempted=retries_done,
                            ),
                        }
                    )
                )
                break

        return validated

    @staticmethod
    def _attempt_repair(query_text: str, constraints: PreservedConstraints) -> str:
        repaired = query_text
        t_low = repaired.lower()
        for ident in constraints.exact_identifiers:
            if ident.lower() not in t_low:
                repaired = f"{repaired} {ident}"
        for dt in constraints.dates:
            if dt.lower() not in t_low:
                repaired = f"{repaired} ({dt})"
        for neg in constraints.negations:
            if neg not in t_low:
                repaired = f"{repaired} ({neg})"
                break
        return repaired
