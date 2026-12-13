"""Module 7.3: Multi-Query Generator for Dense, Sparse & Hybrid Retrieval Diversification."""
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
from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    KeywordExtractionResult,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    TransformedQueryRecord,
)
from agents.agent_07_query_transformation_decomposition.app.services.llm_service import Agent7LLMService
from agents.agent_07_query_transformation_decomposition.app.utils.query_id_generator import QueryIdGenerator


class MultiQueryGenerator:
    """Produces semantically diverse dense, sparse, and hybrid retrieval queries."""

    def __init__(self, llm_service: Optional[Agent7LLMService] = None):
        self.llm = llm_service or Agent7LLMService()

    def generate(
        self,
        *,
        request_id: str,
        parent_query_id: str,
        original_query_id: str,
        query_text: str,
        keywords: KeywordExtractionResult,
        max_variants: int = 3,
        domain: str = "GENERAL",
    ) -> List[TransformedQueryRecord]:
        if max_variants <= 0:
            return []

        candidates: List[tuple[str, TransformedQueryType, str]] = []
        model_ver = "deterministic"

        # 1. Try LLM-driven perspective & retrieval diversification
        if self.llm.is_available:
            out = self.llm.invoke_json(
                prompt_file="multi_query.txt",
                user_payload=f"Domain: {domain}\nCount: {max_variants}\nQuery: {query_text}",
                max_output_tokens=360,
            )
            if out and isinstance(out.get("queries"), list):
                model_ver = self.llm.model_name
                for item in out["queries"]:
                    if isinstance(item, dict) and str(item.get("query_text") or "").strip():
                        qt_raw = str(item.get("query_type") or "hybrid").lower()
                        qtype = (
                            TransformedQueryType.SEMANTIC_DENSE
                            if "dense" in qt_raw
                            else (
                                TransformedQueryType.LEXICAL_SPARSE
                                if "sparse" in qt_raw
                                else TransformedQueryType.HYBRID
                            )
                        )
                        candidates.append((str(item["query_text"]).strip(), qtype, model_ver))

        # 2. Deterministic dense/sparse/perspective variants preserving entities & constraints
        if len(candidates) < max_variants:
            q_low = query_text.lower()
            # Synonym semantic dense paraphrase
            dense_text = query_text
            for term, syns in DEFAULT_TERMINOLOGY_MAP.items():
                pat = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
                if pat.search(dense_text):
                    dense_text = pat.sub(syns[0], dense_text, count=1)
                    break
            if dense_text.lower() != q_low:
                candidates.append((dense_text, TransformedQueryType.SEMANTIC_DENSE, "deterministic"))

            # Sparse BM25 keyword-focused formulation
            sparse_terms = list(dict.fromkeys(keywords.exact_keywords + keywords.acronyms + keywords.domain_terms))
            if sparse_terms:
                sparse_q = f"{' '.join(sparse_terms[:8])} policy guidelines"
                candidates.append((sparse_q, TransformedQueryType.LEXICAL_SPARSE, "deterministic"))

            # Perspective / rule-based hybrid query
            dom_label = domain if domain not in {"GENERAL", "UNKNOWN"} else "enterprise"
            candidates.append(
                (
                    f"Official {dom_label} rules and eligibility requirements for: {query_text.rstrip(' ?.')}",
                    TransformedQueryType.HYBRID,
                    "deterministic",
                )
            )

        records: List[TransformedQueryRecord] = []
        for idx, (txt, qtype, mver) in enumerate(candidates[:max_variants], start=1):
            records.append(
                TransformedQueryRecord(
                    query_id=QueryIdGenerator.next_id(request_id, "MQ", idx, txt),
                    original_query_id=original_query_id,
                    parent_query_id=parent_query_id,
                    query_text=txt,
                    transformation_method=TransformationMethod.MULTI_QUERY,
                    query_type=qtype,
                    retrieval_enabled=True,
                    priority=2 + idx,
                    validation_status=LifecycleStatus.GENERATED,
                    execution_status=LifecycleStatus.GENERATED,
                    model_version=mver,
                    prompt_version=settings.PROMPT_VERSION,
                )
            )
        return records
