"""Section 14: Query Reformulation Service Reusing Agent 7 Without Duplicating Its Internals."""
import hashlib
from typing import Any, List, Optional

from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import Agent12EvaluateRequest


class QueryReformulationService:
    """Delegates query reformulation to Agent 07 when upstream context is available, with deterministic targeted phrasing."""

    @staticmethod
    def build_reformulation_prompt_query(
        *,
        original_query: str,
        missing_components: List[str],
        failure_reason: str,
    ) -> str:
        if missing_components:
            focus = "; ".join(c.strip(" ?.") for c in missing_components[:3] if c.strip())
            if focus and focus.lower() != original_query.strip(" ?.").lower():
                return f"{focus} policy details requirements ({original_query.strip()})"
        if "authority" in failure_reason.lower() or "draft" in failure_reason.lower():
            return f"official approved {original_query.strip()} standard policy"
        if "expired" in failure_reason.lower() or "superseded" in failure_reason.lower():
            return f"latest active {original_query.strip()}"
        return original_query.strip()

    @staticmethod
    def generate_reformulated_queries(
        *,
        request: Agent12EvaluateRequest,
        missing_components: List[str],
        failure_reason: str,
        previous_query_hashes: Optional[set[str]] = None,
        validated_query: Optional[Any] = None,
        routing_plan: Optional[Any] = None,
        max_queries: int = 3,
    ) -> List[str]:
        seen_hashes = set(previous_query_hashes or set())
        seen_hashes.add(hashlib.sha256(request.original_query.strip().lower().encode("utf-8")).hexdigest()[:16])
        for qv in request.query_variants:
            seen_hashes.add(hashlib.sha256(qv.query_text.strip().lower().encode("utf-8")).hexdigest()[:16])

        candidates: List[str] = []

        # Attempt genuine Agent 07 transformation call if upstream validated_query & routing_plan supplied
        if validated_query is not None and routing_plan is not None:
            try:
                from agents.agent_07_query_transformation_decomposition.interface import Agent07Interface

                gap_hint = QueryReformulationService.build_reformulation_prompt_query(
                    original_query=request.original_query,
                    missing_components=missing_components,
                    failure_reason=failure_reason,
                )
                patched_vq = (
                    validated_query.model_copy(update={"normalized_query": gap_hint})
                    if hasattr(validated_query, "model_copy")
                    else validated_query
                )
                a7_resp = Agent07Interface.transform_from_upstream(
                    validated_query=patched_vq,
                    routing_plan=routing_plan,
                )
                for qrec in list(getattr(a7_resp, "queries", []) or []):
                    txt = str(getattr(qrec, "query_text", "")).strip()
                    if txt:
                        candidates.append(txt)
            except Exception:
                pass

        # Ensure targeted gap queries are also prepared deterministically
        for comp in missing_components[:2]:
            comp_clean = comp.strip()
            if comp_clean:
                candidates.append(comp_clean)
        candidates.append(
            QueryReformulationService.build_reformulation_prompt_query(
                original_query=request.original_query,
                missing_components=missing_components,
                failure_reason=failure_reason,
            )
        )

        # Deduplicate against already attempted query hashes
        unique: List[str] = []
        for cand in candidates:
            qh = hashlib.sha256(cand.strip().lower().encode("utf-8")).hexdigest()[:16]
            if qh not in seen_hashes:
                seen_hashes.add(qh)
                unique.append(cand)
            if len(unique) >= max_queries:
                break
        return unique
