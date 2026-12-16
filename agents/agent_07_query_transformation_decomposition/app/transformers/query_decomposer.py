"""Module 7.5: Compound & Comparative Question Decomposer (Cartesian + Multi-Part Split)."""
import json
import re
from typing import List, Optional

from agents.agent_07_query_transformation_decomposition.app.core.config import settings
from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    LifecycleStatus,
    TransformationMethod,
    TransformedQueryType,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    TransformedQueryRecord,
)
from agents.agent_07_query_transformation_decomposition.app.services.llm_service import Agent7LLMService
from agents.agent_07_query_transformation_decomposition.app.utils.query_id_generator import QueryIdGenerator


_COMPARE_PAIR_ASPECTS_RE = re.compile(
    r"^\s*compare\s+(?P<e1>.+?)\s+and\s+(?P<e2>.+?)\s+(?:employee\s+|employees?\s+)?(?P<aspects>.+?)[.?!]*$",
    re.IGNORECASE,
)
_PLACEHOLDER_ENTITY_RE = re.compile(
    r"\b(?:project|entity|system|document|product|company|service|platform)\s+[ABXY12]\b"
    r"|\b(?:first|second|third|1st|2nd|3rd|other)\s+(?:[a-z]+\s+){0,2}(?:project|entity|system|document|product|company|service|platform)s?\b",
    re.IGNORECASE,
)


class QuestionDecomposer:
    """Splits compound or comparative queries into focused atomic retrieval subquestions."""

    def __init__(self, llm_service: Optional[Agent7LLMService] = None):
        self.llm = llm_service or Agent7LLMService()

    def decompose(
        self,
        *,
        request_id: str,
        parent_query_id: str,
        original_query_id: str,
        query_text: str,
        max_subquestions: int = 8,
    ) -> List[TransformedQueryRecord]:
        cap = max(1, min(max_subquestions, settings.AGENT_7_MAX_SUBQUESTIONS))
        items: List[tuple[str, str]] = []
        model_ver = "deterministic"

        # 1. Try LLM structured decomposition when available
        if self.llm.is_available:
            out = self.llm.invoke_json(
                prompt_file="decomposition.txt",
                user_payload=json.dumps({"max_subquestions": cap, "query": query_text}),
                max_output_tokens=500,
            )
            if out and isinstance(out.get("subquestions"), list):
                model_ver = self.llm.model_name
                for sq in out["subquestions"][:cap]:
                    if isinstance(sq, dict) and str(sq.get("query_text") or "").strip():
                        q_candidate = str(sq["query_text"]).strip()
                        ph_matches = _PLACEHOLDER_ENTITY_RE.findall(q_candidate)
                        if any(ph.lower() not in query_text.lower() for ph in ph_matches):
                            continue
                        items.append(
                            (
                                q_candidate,
                                str(sq.get("expected_answer") or "").strip(),
                            )
                        )

        # 2. Deterministic rule decomposition
        if not items:
            items = self._decompose_by_rules(query_text, cap)

        records: List[TransformedQueryRecord] = []
        for idx, (sub_txt, exp_ans) in enumerate(items[:cap], start=1):
            records.append(
                TransformedQueryRecord(
                    query_id=QueryIdGenerator.next_id(request_id, "DEC", idx, sub_txt),
                    original_query_id=original_query_id,
                    parent_query_id=parent_query_id,
                    query_text=sub_txt,
                    transformation_method=TransformationMethod.DECOMPOSED,
                    query_type=TransformedQueryType.ATOMIC_SUBQUERY,
                    retrieval_enabled=True,
                    priority=1,
                    expected_answer=exp_ans,
                    validation_status=LifecycleStatus.GENERATED,
                    execution_status=LifecycleStatus.GENERATED,
                    model_version=model_ver,
                    prompt_version=settings.PROMPT_VERSION,
                )
            )
        return records

    @staticmethod
    def _decompose_by_rules(query: str, cap: int) -> List[tuple[str, str]]:
        # Case A: "Compare permanent and contract employee leave eligibility, annual limits, and carry-forward rules."
        m = _COMPARE_PAIR_ASPECTS_RE.match(query.strip())
        if m:
            e1 = m.group("e1").strip()
            e2 = m.group("e2").strip()
            aspects_raw = m.group("aspects").strip()
            # Prefix context noun if comma list starts with one e.g. "leave eligibility, annual limits, and carry-forward rules"
            raw_parts = [p.strip() for p in re.split(r",\s*(?:and\s+)?|\s+and\s+", aspects_raw) if p.strip()]
            if len(raw_parts) >= 2:
                # Attach shared subject context if applicable (e.g. 'leave' from first part)
                first_words = raw_parts[0].split()
                domain_prefix = first_words[0] if len(first_words) >= 2 and first_words[0].lower() in {"leave", "tax", "expense", "security"} else ""
                results: List[tuple[str, str]] = []
                for aspect in raw_parts:
                    aspect_clean = (
                        f"{domain_prefix} {aspect}"
                        if domain_prefix and domain_prefix.lower() not in aspect.lower()
                        else aspect
                    )
                    for entity in (e1, e2):
                        ent_label = f"{entity} employee" if "employee" not in entity.lower() else entity
                        results.append(
                            (
                                f"What are the {aspect_clean} rules for {ent_label}s?",
                                f"{ent_label} {aspect_clean}",
                            )
                        )
                return results[:cap]

        # Case B: Compare A and B (general comparison)
        comp_m = re.search(
            r"\bcompare\s+(?:our\s+|the\s+)?(.+?)\s+(?:and|vs\.?|versus)\s+(.+?)(?:\s+and\s+(?:explain|summarize).*?)?[.?!]*$",
            query,
            re.IGNORECASE,
        )
        if comp_m:
            left = comp_m.group(1).strip()
            right = comp_m.group(2).strip()
            topic_tail = ""
            if "leave policies" in right.lower():
                topic_tail = "leave policy rules and limits"
            return [
                (f"What are the {left} {topic_tail}".strip() + "?", f"Details for {left}"),
                (f"What are the {right} {topic_tail}".strip() + "?", f"Details for {right}"),
            ][:cap]

        # Case C: Multi-topic comma-and list ("Explain X, Y, and Z")
        list_m = re.match(
            r"^\s*(?:explain|summarize|describe|list|what\s+are(?:\s+our)?)\s+(.+?)[.?!]*$",
            query,
            re.IGNORECASE,
        )
        if list_m and ("," in query or query.count(" and ") >= 1):
            parts = [p.strip() for p in re.split(r",\s*(?:and\s+)?|\s+and\s+", list_m.group(1)) if len(p.strip()) >= 3]
            if len(parts) >= 2:
                return [(f"What are the company rules and details for {p}?", f"Details about {p}") for p in parts[:cap]]

        # Case D: Multi-question marks
        qs = [p.strip() for p in re.split(r"[?;]+", query) if len(p.strip()) >= 5]
        if len(qs) >= 2:
            return [(q if q.endswith("?") else f"{q}?", f"Sub-question {i}") for i, q in enumerate(qs[:cap], 1)]

        # Case E: Unnamed comparative retrieval ("Compare the technologies used in two connected projects")
        if re.search(r"\b(?:compare|comparison|contrast|differences?\s+between)\b", query, re.IGNORECASE):
            if re.search(r"\b(?:technolog(?:y|ies)|tech(?:nical)?\s*stack|skills?|frameworks?|tools?|languages?)\b", query, re.IGNORECASE):
                return [
                    ("What projects, applications, or systems are documented?", "Documented projects or applications"),
                    ("What technologies, frameworks, databases, APIs, and skills are documented for each project?", "Technologies per project"),
                ][:cap]
            return [
                ("What items, projects, or policies are documented?", "Candidate items or entities"),
                ("What key attributes, rules, and details apply to each?", "Attributes per item"),
            ][:cap]

        return []
