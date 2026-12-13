"""Provenance Preservation & Output Builder Service for Agent 11."""
from typing import Any, Dict, List

from agents.agent_11_cross_encoder_reranking.app.config.reranker_config import RerankerModelSpec
from agents.agent_11_cross_encoder_reranking.app.schemas.output_schema import (
    OriginalRetrievalScores,
    RerankedCandidateOutput,
    RerankingScoreDetail,
)
from agents.agent_11_cross_encoder_reranking.app.services.ranking_service import ScoredCandidate


class ProvenanceService:
    """Assembles immutable RerankedCandidateOutput retaining original scores, ranks & source lineage."""

    @staticmethod
    def build_outputs(
        items: List[ScoredCandidate],
        *,
        spec: RerankerModelSpec,
    ) -> List[RerankedCandidateOutput]:
        outputs: List[RerankedCandidateOutput] = []
        for item in items:
            c = item.prepared.candidate
            meta: Dict[str, Any] = dict(c.metadata or {})
            meta.setdefault("knowledge_base_id", c.knowledge_base_id)
            meta.setdefault("document_version", c.document_version)
            meta.setdefault("chunk_version", c.chunk_version)
            meta["model_id"] = spec.model_id
            meta["model_revision"] = spec.model_revision

            outputs.append(
                RerankedCandidateOutput(
                    chunk_id=c.chunk_id,
                    parent_chunk_id=c.parent_chunk_id,
                    document_id=c.document_id,
                    tenant_id=c.tenant_id,
                    text=item.prepared.original_text,
                    original_scores=OriginalRetrievalScores(
                        dense_score=c.dense_score,
                        sparse_score=c.sparse_score,
                        fusion_score=c.fusion_score,
                        dense_rank=c.dense_rank,
                        sparse_rank=c.sparse_rank,
                        fusion_rank=c.fusion_rank,
                    ),
                    reranking=RerankingScoreDetail(
                        raw_score=item.raw_score,
                        normalized_score=item.normalized_score,
                        reranker_rank=item.reranker_rank,
                        score_computed=item.score_computed,
                        truncated=item.truncated,
                        query_tokens=item.query_tokens,
                        doc_tokens=item.doc_tokens,
                    ),
                    retrieval_sources=item.prepared.retrieval_sources,
                    query_ids=item.prepared.query_ids,
                    subquestion_ids=item.prepared.subquestion_ids,
                    hyde_assisted=c.hyde_assisted,
                    metadata=meta,
                )
            )
        return outputs
