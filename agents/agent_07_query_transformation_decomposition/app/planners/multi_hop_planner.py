"""Section 8: Dependency-Aware Multi-Hop Query Planner."""
import json
import re
from typing import List, Optional

from agents.agent_07_query_transformation_decomposition.app.core.config import settings
from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    LifecycleStatus,
    TransformationMethod,
    TransformedQueryType,
)
from agents.agent_07_query_transformation_decomposition.app.planners.dependency_builder import (
    TransformationDependencyBuilder,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    ExtractedEntityItem,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_plan_schema import (
    MultiHopPlan,
    MultiHopStep,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    TransformedQueryRecord,
)
from agents.agent_07_query_transformation_decomposition.app.services.llm_service import Agent7LLMService
from agents.agent_07_query_transformation_decomposition.app.utils.query_id_generator import QueryIdGenerator


class MultiHopPlanner:
    """Plans sequential and parallel dependency-chained retrieval hops without executing retrieval."""

    def __init__(self, llm_service: Optional[Agent7LLMService] = None):
        self.llm = llm_service or Agent7LLMService()

    def plan(
        self,
        *,
        request_id: str,
        parent_query_id: str,
        original_query_id: str,
        query_text: str,
        entities: List[ExtractedEntityItem],
        max_hops: int = 6,
    ) -> tuple[MultiHopPlan, List[TransformedQueryRecord]]:
        cap = max(1, min(max_hops, settings.AGENT_7_MAX_HOPS))
        raw_hops: List[dict] = []
        model_ver = "deterministic"

        if self.llm.is_available:
            out = self.llm.invoke_json(
                prompt_file="multi_hop_planning.txt",
                user_payload=json.dumps({"max_hops": cap, "query": query_text}),
                max_output_tokens=450,
            )
            if out and isinstance(out.get("hops"), list):
                model_ver = self.llm.model_name
                raw_hops = [h for h in out["hops"][:cap] if isinstance(h, dict) and str(h.get("query_text") or "").strip()]

        if not raw_hops:
            raw_hops = self._plan_deterministic_hops(query_text, entities, cap)

        if not raw_hops:
            return MultiHopPlan(required=False, dag_valid=True), []

        # Map logical hop_id (H1, H2...) to unique query_ids
        logical_to_qid: dict[str, str] = {}
        for idx, h in enumerate(raw_hops, start=1):
            lid = str(h.get("hop_id") or f"H{idx}")
            qtxt = str(h["query_text"]).strip()
            logical_to_qid[lid] = QueryIdGenerator.next_id(request_id, "HOP", idx, qtxt)

        steps: List[MultiHopStep] = []
        records: List[TransformedQueryRecord] = []

        for idx, h in enumerate(raw_hops, start=1):
            lid = str(h.get("hop_id") or f"H{idx}")
            qid = logical_to_qid[lid]
            deps_qids = [
                logical_to_qid[str(d)]
                for d in (h.get("dependencies") or [])
                if str(d) in logical_to_qid
            ]
            qtxt = str(h["query_text"]).strip()
            exp_ev = str(h.get("expected_evidence") or "")

            steps.append(
                MultiHopStep(
                    hop_id=lid,
                    hop_order=idx,
                    query_id=qid,
                    query_text=qtxt,
                    dependencies=deps_qids,
                    expected_evidence=exp_ev,
                )
            )
            records.append(
                TransformedQueryRecord(
                    query_id=qid,
                    original_query_id=original_query_id,
                    parent_query_id=parent_query_id,
                    query_text=qtxt,
                    transformation_method=TransformationMethod.MULTI_HOP,
                    query_type=TransformedQueryType.HOP_STEP,
                    retrieval_enabled=True,
                    priority=idx,
                    dependencies=deps_qids,
                    expected_answer=exp_ev,
                    validation_status=LifecycleStatus.GENERATED,
                    execution_status=LifecycleStatus.GENERATED,
                    model_version=model_ver,
                    prompt_version=settings.PROMPT_VERSION,
                )
            )

        waves, _, dag_valid, cyc, errs = TransformationDependencyBuilder.build_waves(
            queries=records, hop_steps=steps
        )
        plan = MultiHopPlan(
            required=True,
            steps=steps,
            execution_waves=waves,
            dag_valid=dag_valid,
            cycle_detected=cyc,
            errors=errs,
        )
        if not dag_valid:
            return plan, []
        return plan, records

    @staticmethod
    def _plan_deterministic_hops(
        query_text: str,
        entities: List[ExtractedEntityItem],
        cap: int,
    ) -> List[dict]:
        q_low = query_text.lower()
        dur = next((e.original_value for e in entities if e.entity_type == "DURATION_OR_QUANTITY"), "the requested threshold")

        if "manager" in q_low and "approve" in q_low:
            return [
                {
                    "hop_id": "H1",
                    "query_text": "Identify the relevant employee department and organizational unit.",
                    "dependencies": [],
                    "expected_evidence": "Verified department identifier",
                },
                {
                    "hop_id": "H2",
                    "query_text": "Retrieve the department manager or reporting authority for the identified department.",
                    "dependencies": ["H1"],
                    "expected_evidence": "Department manager role and authority level",
                },
                {
                    "hop_id": "H3",
                    "query_text": f"Retrieve the leave approval policy rules and limits covering {dur}.",
                    "dependencies": [],
                    "expected_evidence": "Official approval threshold matrix",
                },
                {
                    "hop_id": "H4",
                    "query_text": f"Determine whether the department manager from H2 has authority to approve leave requests matching {dur} under the policy from H3.",
                    "dependencies": ["H2", "H3"],
                    "expected_evidence": "Verified approval eligibility decision",
                },
            ][:cap]

        # Generic 2-hop split on sequential conjunctions
        split_m = re.match(r"^\s*(.+?)\s+and\s+(?:then\s+)?(determine|verify|check|evaluate)\s+(.+?)[.?!]*$", query_text, re.IGNORECASE)
        if split_m:
            first_step = split_m.group(1).strip()
            second_verb = split_m.group(2).strip()
            second_step = split_m.group(3).strip()
            return [
                {
                    "hop_id": "H1",
                    "query_text": first_step,
                    "dependencies": [],
                    "expected_evidence": "Prerequisite factual entity or record",
                },
                {
                    "hop_id": "H2",
                    "query_text": f"{second_verb.capitalize()} {second_step} using evidence from H1.",
                    "dependencies": ["H1"],
                    "expected_evidence": "Resolved downstream conclusion",
                },
            ][:cap]
        return []
