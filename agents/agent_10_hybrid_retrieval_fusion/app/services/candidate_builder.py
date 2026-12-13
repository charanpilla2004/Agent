"""Candidate Builder & Final Output Validator Services for Agent 10."""
import math
from typing import Dict, List, Tuple

from agents.agent_10_hybrid_retrieval_fusion.app.exceptions.fusion_exceptions import FusionValidationError
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_response import (
    FusionStatus,
    HybridFusedCandidate,
    HybridFusionResponse,
    RetrieverContribution,
)
from agents.agent_10_hybrid_retrieval_fusion.app.services.deduplication_service import MergedCandidateEntry


class CandidateBuilder:
    """Assembles immutable HybridFusedCandidate models preserving all provenance & HyDE annotations."""

    @staticmethod
    def build_all(
        registry: Dict[str, MergedCandidateEntry],
        scored: Dict[str, Tuple[float, List[RetrieverContribution]]],
    ) -> List[HybridFusedCandidate]:
        built: List[HybridFusedCandidate] = []
        for ckey, entry in registry.items():
            f_score, contribs = scored[ckey]
            src_meta = dict(entry.source_metadata)
            if entry.hyde_assisted:
                src_meta["hyde_assisted"] = True
                src_meta["hyde_evidence_warning"] = "Retrieved via hypothetical HyDE expansion; verify against document text."
            built.append(
                HybridFusedCandidate(
                    chunk_id=entry.chunk_id,
                    parent_chunk_id=entry.parent_chunk_id,
                    document_id=entry.document_id,
                    tenant_id=entry.tenant_id,
                    knowledge_base_id=entry.knowledge_base_id,
                    document_version=entry.document_version,
                    chunk_version=entry.chunk_version,
                    text=entry.text,
                    parent_text=entry.parent_text,
                    retrieval_sources=sorted(entry.retrieval_sources),
                    original_ranks=entry.original_ranks,
                    original_scores=entry.original_scores,
                    query_ids=entry.query_ids,
                    subquestion_ids=entry.subquestion_ids,
                    retrieval_execution_ids=entry.retrieval_execution_ids,
                    hyde_assisted=entry.hyde_assisted,
                    individual_fusion_contributions=contribs,
                    fusion_score=f_score,
                    final_rank=1,  # Assigned deterministically by RankingService
                    source_metadata=src_meta,
                )
            )
        return built


class OutputValidator:
    """Validates fused output contract before emitting to downstream Agent 11 Reranking."""

    @staticmethod
    def validate(response: HybridFusionResponse) -> HybridFusionResponse:
        seen_cids: set[tuple[str, str, int, str, str]] = set()
        for c in response.candidates:
            if c.tenant_id != response.tenant_id:
                raise FusionValidationError(
                    f"Output validation blocked cross-tenant candidate '{c.chunk_id}'."
                )
            if math.isnan(c.fusion_score) or math.isinf(c.fusion_score):
                raise FusionValidationError(f"Non-finite fusion_score on candidate '{c.chunk_id}'.")
            ident = (c.tenant_id, c.document_id, c.document_version, c.chunk_version, c.chunk_id)
            if ident in seen_cids:
                raise FusionValidationError(f"Duplicate candidate '{ident}' leaked past deduplication.")
            seen_cids.add(ident)

        if response.status == FusionStatus.FAILED and response.candidates:
            return response.model_copy(update={"status": FusionStatus.PARTIAL_SUCCESS})
        return response
