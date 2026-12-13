"""Execution Plan Resolver interpreting Agent 6 & Agent 7 retrieval directives."""
from typing import List

from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import (
    DenseQueryItem,
    DenseRetrievalRequest,
)
from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.core.exceptions import DenseValidationError


class ExecutionPlanResolver:
    """Resolves which queries to execute without duplicating Agent 7 transformation logic."""

    @staticmethod
    def resolve_queries(request: DenseRetrievalRequest) -> List[DenseQueryItem]:
        budget = int(
            request.execution_context.get("max_queries")
            or settings.MAX_QUERIES_PER_REQUEST
        )
        budget = max(1, min(budget, settings.MAX_QUERIES_PER_REQUEST))

        filtered: List[DenseQueryItem] = []
        for q in request.queries:
            q_type = (q.type or "original").strip().lower()
            # Respect Agent 6 / Agent 7 flags: ignore gated query classes unless nothing else remains
            if q_type in {"decomposed", "subquestion"} and not request.decomposition_required:
                continue
            if q_type in {"rag_fusion", "multi_query"} and not request.rag_fusion_required:
                continue
            filtered.append(q)

        # Fallback if strict gating stripped every candidate but client passed explicit queries
        candidates = filtered if filtered else list(request.queries)

        # Order by priority ascending, keeping original/rewritten deterministic first
        type_order = {"original": 0, "rewritten": 1, "expanded": 2, "hyde": 3, "decomposed": 4, "rag_fusion": 5}
        candidates.sort(key=lambda item: (item.priority, type_order.get(item.type.lower(), 6), item.query_id))

        # Deduplicate normalized query texts without dropping originating_query_id link
        seen_texts: set[str] = set()
        selected: List[DenseQueryItem] = []
        for item in candidates:
            norm = " ".join(item.text.strip().lower().split())
            if norm in seen_texts:
                continue
            seen_texts.add(norm)
            if not item.original_query_id:
                item = item.model_copy(update={"original_query_id": request.queries[0].query_id})
            selected.append(item)
            if len(selected) >= budget:
                break

        if not selected:
            raise DenseValidationError("Execution plan resolved zero runnable dense queries.")
        return selected
