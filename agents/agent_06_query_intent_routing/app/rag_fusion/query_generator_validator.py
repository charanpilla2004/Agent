"""Module 12.3: Validator for Generated RAG-Fusion Search Queries."""
import re
from typing import List, Tuple

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import GeneratedSearchQuery
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext


class QueryGeneratorValidator:
    """Validates diversity, deduplication, date/entity preservation, count bounds, and tenant lock."""

    @staticmethod
    def validate(
        *,
        original_query: str,
        generated_queries: List[GeneratedSearchQuery],
        security_context: AuthenticatedContext,
    ) -> Tuple[List[GeneratedSearchQuery], List[str]]:
        warnings: List[str] = []
        orig_dates = RuleClassifier.extract_signals(original_query)["years_or_versions"]

        deduped: List[GeneratedSearchQuery] = []
        seen_norm: set[str] = set()
        max_q = settings.RAG_FUSION_MAX_QUERIES

        for gq in generated_queries:
            # Enforce exact tenant binding
            if gq.tenant_id != security_context.tenant_id:
                warnings.append(f"Dropped RAG-Fusion query '{gq.query_id}' due to tenant mismatch.")
                continue

            norm = re.sub(r"\s+", " ", gq.query_text.lower().strip(" ?.!"))
            if not norm or norm in seen_norm:
                continue

            # Ensure date/year preservation on non-subquery-specific original variants when dates existed
            if orig_dates and gq.target_sub_query_id is None and not gq.is_original:
                missing = [d for d in orig_dates if d.lower() not in gq.query_text.lower()]
                if missing:
                    gq = gq.model_copy(update={"query_text": f"{gq.query_text} ({', '.join(missing)})"})

            seen_norm.add(norm)
            deduped.append(gq)
            if len(deduped) >= max_q:
                break

        # Guarantee original query is always present
        if not any(q.is_original for q in deduped):
            orig_entry = GeneratedSearchQuery(
                query_id="RF-001",
                query_text=original_query,
                is_original=True,
                generation_method="ORIGINAL",
                preserved_dates=orig_dates,
                tenant_id=security_context.tenant_id,
            )
            deduped.insert(0, orig_entry)
            deduped = deduped[:max_q]

        return deduped, warnings
