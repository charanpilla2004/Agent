"""Module 7.2: Configurable Synonym & Domain Terminology Query Expander."""
import re
from typing import List, Optional

from agents.agent_07_query_transformation_decomposition.app.core.config import (
    DEFAULT_TERMINOLOGY_MAP,
    settings,
)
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


class QueryExpander:
    """Expands queries using configurable enterprise terminology and optional LLM assistance."""

    def __init__(
        self,
        llm_service: Optional[Agent7LLMService] = None,
        terminology_map: Optional[dict[str, List[str]]] = None,
    ):
        self.llm = llm_service or Agent7LLMService()
        self.terminology = terminology_map or DEFAULT_TERMINOLOGY_MAP

    def expand(
        self,
        *,
        request_id: str,
        parent_query_id: str,
        original_query_id: str,
        query_text: str,
        domain: str = "GENERAL",
    ) -> Optional[TransformedQueryRecord]:
        q_low = query_text.lower()
        expansions: List[str] = []

        for key, syns in self.terminology.items():
            if re.search(rf"\b{re.escape(key)}\b", q_low):
                for syn in syns[:2]:
                    if syn.lower() not in q_low and syn not in expansions:
                        expansions.append(syn)

        expanded_query: Optional[str] = None
        model_ver = "deterministic_terminology"

        if self.llm.is_available:
            out = self.llm.invoke_json(
                prompt_file="query_expansion.txt",
                user_payload=f"Domain: {domain}\nQuery: {query_text}",
                max_output_tokens=200,
            )
            if out and isinstance(out.get("expanded_query"), str) and out["expanded_query"].strip():
                expanded_query = out["expanded_query"].strip()
                model_ver = self.llm.model_name

        if not expanded_query:
            if not expansions:
                return None
            expanded_query = f"{query_text.rstrip(' ?.')} ({', '.join(expansions[:4])})"

        if expanded_query.lower() == query_text.lower():
            return None

        return TransformedQueryRecord(
            query_id=QueryIdGenerator.next_id(request_id, "EX", 1, expanded_query),
            original_query_id=original_query_id,
            parent_query_id=parent_query_id,
            query_text=expanded_query,
            transformation_method=TransformationMethod.EXPANDED,
            query_type=TransformedQueryType.LEXICAL_SPARSE,
            retrieval_enabled=True,
            priority=3,
            validation_status=LifecycleStatus.GENERATED,
            execution_status=LifecycleStatus.GENERATED,
            model_version=model_ver,
            prompt_version=settings.PROMPT_VERSION,
        )
