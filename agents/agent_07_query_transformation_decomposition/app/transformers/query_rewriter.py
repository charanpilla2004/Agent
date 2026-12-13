"""Module 7.1: Constraint-Preserving Query Rewriter."""
import re
from typing import Optional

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
from agents.agent_07_query_transformation_decomposition.app.utils.text_normalizer import (
    clean_whitespace_preserve_content,
)


_COMMON_SPELL_FIXES = {
    "polcy": "policy",
    "leavs": "leaves",
    "employe": "employee",
    "employes": "employees",
    "permanant": "permanent",
    "contarct": "contract",
    "eligiblity": "eligibility",
    "reimbursment": "reimbursement",
    "securty": "security",
    "comapre": "compare",
}


class QueryRewriter:
    """Rewrites queries into self-contained retrieval form without dropping constraints."""

    def __init__(self, llm_service: Optional[Agent7LLMService] = None):
        self.llm = llm_service or Agent7LLMService()

    def rewrite(
        self,
        *,
        request_id: str,
        parent_query_id: str,
        original_query_id: str,
        resolved_query: str,
        domain: str = "GENERAL",
    ) -> Optional[TransformedQueryRecord]:
        base = clean_whitespace_preserve_content(resolved_query)
        if not base:
            return None

        # Fix common typos safely without altering IDs or numbers
        fixed = base
        for wrong, right in _COMMON_SPELL_FIXES.items():
            fixed = re.sub(rf"\b{wrong}\b", right, fixed, flags=re.IGNORECASE)

        rewritten: Optional[str] = None
        model_ver = "deterministic"

        if self.llm.is_available:
            out = self.llm.invoke_json(
                prompt_file="query_rewriting.txt",
                user_payload=f"Domain: {domain}\nQuery: {fixed}",
                max_output_tokens=220,
            )
            if out and isinstance(out.get("rewritten_query"), str) and len(out["rewritten_query"].strip()) >= 5:
                rewritten = clean_whitespace_preserve_content(out["rewritten_query"])
                model_ver = self.llm.model_name

        if not rewritten:
            rewritten = self._deterministic_rewrite(fixed, domain)

        if rewritten.lower() == base.lower():
            return None

        return TransformedQueryRecord(
            query_id=QueryIdGenerator.next_id(request_id, "RW", 1, rewritten),
            original_query_id=original_query_id,
            parent_query_id=parent_query_id,
            query_text=rewritten,
            transformation_method=TransformationMethod.REWRITTEN,
            query_type=TransformedQueryType.HYBRID,
            retrieval_enabled=True,
            priority=2,
            validation_status=LifecycleStatus.GENERATED,
            execution_status=LifecycleStatus.GENERATED,
            model_version=model_ver,
            prompt_version=settings.PROMPT_VERSION,
        )

    @staticmethod
    def _deterministic_rewrite(query: str, domain: str) -> str:
        q_low = query.lower()
        if re.search(r"\bhow\s+many\s+leaves\s+can\s+i\s+take\b", q_low):
            return "What is the maximum number of leave days an employee is entitled to take under the company's leave policy?"
        if re.match(r"^can\s+i\s+(.+)\??$", q_low):
            inner = re.sub(r"^can\s+i\s+", "", query, flags=re.IGNORECASE).rstrip(" ?")
            return f"Under the company's {domain if domain != 'GENERAL' else 'internal'} policy, are employees eligible to {inner}?"
        if re.search(r"\bi\s+", q_low) or re.search(r"\bmy\b", q_low):
            normalized = re.sub(r"\bcan\s+i\b", "can an employee", query, flags=re.IGNORECASE)
            normalized = re.sub(r"\bmy\b", "an employee's", normalized, flags=re.IGNORECASE)
            normalized = re.sub(r"\bi\b", "an employee", normalized, flags=re.IGNORECASE)
            return normalized
        return query
