"""Chunk Deduplication & Provenance Aggregation without Overwriting Similarity Scores."""
from typing import Dict, List

from agents.agent_08_dense_retrieval.app.api.schemas.response_schema import (
    RetrievedCandidate,
)


def deduplicate_candidates(
    candidates: List[RetrievedCandidate],
) -> List[RetrievedCandidate]:
    """Deduplicates candidates across multi-query/RAG-Fusion lists by stable chunk_id.

    Preserves the highest dense similarity score (without computing RRF) and merges
    all originating query_ids and per-query ranks for downstream Agent 10 fusion.
    """
    by_chunk: Dict[str, RetrievedCandidate] = {}

    for cand in candidates:
        existing = by_chunk.get(cand.chunk_id)
        if existing is None:
            by_chunk[cand.chunk_id] = cand
            continue

        merged_qids = list(dict.fromkeys(existing.query_ids + cand.query_ids))
        merged_orig_qids = list(dict.fromkeys(existing.originating_query_ids + cand.originating_query_ids))
        merged_ranks = {**existing.retrieval_metadata.rank_per_query, **cand.retrieval_metadata.rank_per_query}
        merged_raw_scores = {
            **existing.retrieval_metadata.raw_scores_per_query,
            **cand.retrieval_metadata.raw_scores_per_query,
        }

        # Keep highest raw dense similarity score as representative dense score
        winner = cand if cand.similarity_score > existing.similarity_score else existing
        new_meta = winner.retrieval_metadata.model_copy(
            update={
                "rank_per_query": merged_ranks,
                "raw_scores_per_query": merged_raw_scores,
            }
        )
        by_chunk[cand.chunk_id] = winner.model_copy(
            update={
                "query_ids": merged_qids,
                "originating_query_ids": merged_orig_qids,
                "retrieval_metadata": new_meta,
            }
        )

    deduped = list(by_chunk.values())
    deduped.sort(key=lambda c: (-c.similarity_score, c.chunk_id))
    return deduped
