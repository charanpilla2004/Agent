"""Module 7.4: HyDE Generator (Hypothetical Document Embeddings) reusing Agent 04 DenseEmbedder."""
import re
from typing import Any, List, Optional

from agents.agent_04_indexing_embedding.app.core.dense_embedder import DenseEmbedder
from agents.agent_07_query_transformation_decomposition.app.core.config import settings
from agents.agent_07_query_transformation_decomposition.app.core.constants import LifecycleStatus
from agents.agent_07_query_transformation_decomposition.app.monitoring.metrics import AGENT7_HYDE_USAGE_TOTAL
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    HyDEPassageRecord,
)
from agents.agent_07_query_transformation_decomposition.app.services.llm_service import Agent7LLMService
from agents.agent_07_query_transformation_decomposition.app.utils.query_id_generator import QueryIdGenerator


class HyDEGenerator:
    """Generates non-authoritative hypothetical reference passages and embeds them via DenseEmbedder."""

    def __init__(
        self,
        llm_service: Optional[Agent7LLMService] = None,
        embedder: Optional[Any] = None,
    ):
        self.llm = llm_service or Agent7LLMService()
        self._embedder = embedder

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = DenseEmbedder(
                model_name=settings.EMBEDDING_MODEL,
                dimension=settings.EMBEDDING_DIMENSION,
            )
        return self._embedder

    def generate(
        self,
        *,
        request_id: str,
        parent_query_id: str,
        original_query_id: str,
        query_text: str,
        domain: str = "GENERAL",
        max_passages: int = 1,
    ) -> tuple[List[HyDEPassageRecord], int]:
        """Generates hypothetical passage(s) and computes embedding(s). Returns (passages, embedding_calls)."""
        if max_passages <= 0:
            return [], 0

        passages: List[HyDEPassageRecord] = []
        embedding_calls = 0

        for idx in range(1, max_passages + 1):
            hypo_text: Optional[str] = None
            if self.llm.is_available:
                out = self.llm.invoke_json(
                    prompt_file="hyde.txt",
                    user_payload=f"Domain: {domain}\nQuery: {query_text}",
                    max_output_tokens=220,
                )
                if out and isinstance(out.get("hypothetical_passage"), str) and len(out["hypothetical_passage"].strip()) >= 15:
                    hypo_text = out["hypothetical_passage"].strip()

            if not hypo_text:
                hypo_text = self._deterministic_hypothetical_passage(query_text, domain)

            vector: List[float] = []
            computed = False
            try:
                embedder = self._get_embedder()
                # HyDE passages resemble documents, so embed with document orientation (is_query=False)
                vector = embedder.embed_text(hypo_text, is_query=False)
                embedding_calls += 1
                computed = bool(vector and len(vector) == settings.EMBEDDING_DIMENSION)
                AGENT7_HYDE_USAGE_TOTAL.labels(outcome="success" if computed else "invalid_dim").inc()
            except Exception:
                # Safe fallback: skip HyDE embedding without blocking original-query retrieval
                AGENT7_HYDE_USAGE_TOTAL.labels(outcome="embedding_failed").inc()
                return [], embedding_calls

            if not computed:
                return [], embedding_calls

            passages.append(
                HyDEPassageRecord(
                    passage_id=QueryIdGenerator.next_id(request_id, "HYDE", idx, hypo_text),
                    original_query_id=original_query_id,
                    parent_query_id=parent_query_id,
                    hypothetical_text=hypo_text,
                    is_hypothetical=True,
                    authoritative_evidence=False,
                    domain=domain,
                    embedding_model=settings.EMBEDDING_MODEL,
                    embedding_dimension=len(vector),
                    embedding_vector=vector,
                    embedding_computed=True,
                    validation_status=LifecycleStatus.VALIDATED,
                )
            )

        return passages, embedding_calls

    @staticmethod
    def _deterministic_hypothetical_passage(query_text: str, domain: str) -> str:
        clean_q = re.sub(r"[?!]+$", "", query_text.strip())
        dom_label = domain if domain not in {"GENERAL", "UNKNOWN"} else "Enterprise"
        return (
            f"{dom_label} Policy Reference Section: This section defines official eligibility rules, "
            f"governance criteria, operational limits, and approval procedures applicable to '{clean_q}'. "
            "Specific numerical thresholds, effective dates, and exceptions are governed by the authoritative "
            "tenant policy document corresponding to this subject."
        )
