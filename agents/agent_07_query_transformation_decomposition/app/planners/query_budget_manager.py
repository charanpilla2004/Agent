"""Section 12: Configurable Global Query & Token Budget Enforcer."""
from typing import List, Tuple

from agents.agent_07_query_transformation_decomposition.app.core.config import settings
from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    LifecycleStatus,
    QueryComplexityLevel,
    TransformationMethod,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    TransformationConfigInput,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_plan_schema import (
    QueryBudgetReport,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    TransformedQueryRecord,
)


class QueryBudgetManager:
    """Enforces complexity-tiered and global transformation caps while protecting the original query."""

    @staticmethod
    def max_additional_variants_for_tier(
        complexity: QueryComplexityLevel,
        cfg: TransformationConfigInput,
    ) -> int:
        if complexity == QueryComplexityLevel.SIMPLE:
            tier_cap = settings.SIMPLE_MAX_VARIANTS
        elif complexity in {QueryComplexityLevel.COMPOUND, QueryComplexityLevel.CONTEXT_DEPENDENT, QueryComplexityLevel.AMBIGUOUS}:
            tier_cap = settings.COMPOUND_MAX_VARIANTS
        else:
            tier_cap = settings.COMPLEX_MAX_VARIANTS
        return min(tier_cap, cfg.max_generated_queries)

    @staticmethod
    def enforce(
        *,
        queries: List[TransformedQueryRecord],
        complexity: QueryComplexityLevel,
        cfg: TransformationConfigInput,
        llm_input_tokens: int = 0,
        llm_output_tokens: int = 0,
        embedding_calls: int = 0,
        execution_time_ms: float = 0.0,
    ) -> Tuple[List[TransformedQueryRecord], QueryBudgetReport]:
        max_variants = QueryBudgetManager.max_additional_variants_for_tier(complexity, cfg)
        max_subs = cfg.max_subquestions

        selected: List[TransformedQueryRecord] = []
        discarded = 0
        additional_count = 0
        subquestion_count = 0
        budget_exhausted = False

        # Priority sort: Original first, then priority asc
        ordered = sorted(
            queries,
            key=lambda q: (0 if q.transformation_method == TransformationMethod.ORIGINAL else 1, q.priority),
        )

        for q in ordered:
            if q.validation_status == LifecycleStatus.FAILED:
                continue

            if q.transformation_method == TransformationMethod.ORIGINAL:
                selected.append(q.model_copy(update={"retrieval_enabled": True, "execution_status": LifecycleStatus.SELECTED}))
                continue

            if q.transformation_method in {TransformationMethod.DECOMPOSED, TransformationMethod.MULTI_HOP}:
                if subquestion_count < max_subs:
                    subquestion_count += 1
                    selected.append(q.model_copy(update={"execution_status": LifecycleStatus.SELECTED}))
                else:
                    budget_exhausted = True
                    discarded += 1
                    selected.append(q.model_copy(update={"retrieval_enabled": False, "execution_status": LifecycleStatus.SKIPPED}))
                continue

            # Additional transformation variants (rewritten, expanded, multi_query, followup_resolved)
            if additional_count < max_variants:
                additional_count += 1
                selected.append(q.model_copy(update={"execution_status": LifecycleStatus.SELECTED}))
            else:
                budget_exhausted = True
                discarded += 1
                selected.append(q.model_copy(update={"retrieval_enabled": False, "execution_status": LifecycleStatus.SKIPPED}))

        # Cost estimation (~$0.075 / 1M input, ~$0.30 / 1M output Flash pricing reference)
        est_cost = round((llm_input_tokens * 0.000000075) + (llm_output_tokens * 0.0000003), 6)

        report = QueryBudgetReport(
            complexity_tier=complexity.value,
            max_additional_variants=max_variants,
            max_subquestions=max_subs,
            max_hyde_passages=cfg.max_hyde_passages,
            max_retries=cfg.max_retries,
            generated_query_count=len(queries),
            selected_query_count=sum(1 for q in selected if q.retrieval_enabled),
            discarded_by_budget_count=discarded,
            llm_input_tokens=llm_input_tokens,
            llm_output_tokens=llm_output_tokens,
            embedding_calls=embedding_calls,
            estimated_cost_usd=est_cost,
            execution_time_ms=round(execution_time_ms, 2),
            budget_exhausted=budget_exhausted,
        )
        return selected, report
