"""Module 11.5: Decomposition Validator ensuring DAG safety, dedup, entity/date & tenant preservation."""
import re
from typing import List, Tuple

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.decomposition.dependency_builder import DependencyBuilder
from agents.agent_06_query_intent_routing.app.schemas.decomposition import SubQuery
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext


class DecompositionValidator:
    """Validates sub-queries against security, deduplication, entity preservation, and DAG invariants."""

    @staticmethod
    def validate(
        *,
        original_query: str,
        sub_queries: List[SubQuery],
        security_context: AuthenticatedContext,
    ) -> Tuple[List[SubQuery], List[List[str]], List[str]]:
        errors: List[str] = []

        # 1. Deduplicate semantically identical sub-queries while fixing dependency references
        deduped: List[SubQuery] = []
        seen_norm: dict[str, str] = {}
        id_remap: dict[str, str] = {}

        for sq in sub_queries:
            norm_text = re.sub(r"\s+", " ", sq.sub_query.lower().strip(" ?.!"))
            if norm_text in seen_norm:
                id_remap[sq.sub_query_id] = seen_norm[norm_text]
                continue
            # Security: forcibly re-pin tenant_id & user_id to verified context
            if sq.tenant_id != security_context.tenant_id or sq.user_id != security_context.user_id:
                errors.append(f"Sub-query '{sq.sub_query_id}' attempted unauthorized identity drift.")
                continue
            seen_norm[norm_text] = sq.sub_query_id
            id_remap[sq.sub_query_id] = sq.sub_query_id
            deduped.append(sq)

        for sq in deduped:
            sq.dependencies = list(
                dict.fromkeys(id_remap.get(d, d) for d in sq.dependencies if id_remap.get(d, d) != sq.sub_query_id)
            )

        # 2. Enforce configured sub-query count cap
        max_sq = settings.QUERY_DECOMPOSITION_MAX_SUBQUERIES
        if len(deduped) > max_sq:
            errors.append(f"Sub-query count ({len(deduped)}) exceeded maximum limit ({max_sq}).")
            deduped = deduped[:max_sq]

        if not deduped:
            errors.append("No valid sub-queries remained after validation.")
            return [], [], errors

        # 3. Validate critical date / version entity preservation across combined sub-queries
        orig_signals = RuleClassifier.extract_signals(original_query)
        combined_text = " ".join(sq.sub_query.lower() for sq in deduped)
        missing_dates = [yr for yr in orig_signals["years_or_versions"] if yr.lower() not in combined_text]
        if missing_dates:
            errors.append(f"Decomposition omitted required date/version markers: {missing_dates}")

        # 4. Validate DAG acyclicity & build topological execution waves
        waves, dag_errors = DependencyBuilder.build_execution_waves(deduped)
        errors.extend(dag_errors)

        return deduped, waves, errors
