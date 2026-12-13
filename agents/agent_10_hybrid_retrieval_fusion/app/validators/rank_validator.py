"""Per-List Rank Consistency & Tie-Resolution Validator for Agent 10."""
from typing import Dict, List, Tuple

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import RawRetrievalCandidate


class RankValidator:
    """Normalizes duplicate ranks or duplicate chunks within the same (retriever, query_id) list."""

    @staticmethod
    def validate_and_resolve_list(
        candidates: List[RawRetrievalCandidate],
    ) -> Tuple[List[RawRetrievalCandidate], int]:
        """Deduplicates within single (retriever, query_id, execution_id) list & fixes duplicate ranks deterministically."""
        grouped: Dict[tuple[str, str], List[RawRetrievalCandidate]] = {}
        for c in candidates:
            grouped.setdefault((c.retriever.value, c.query_id), []).append(c)

        resolved: List[RawRetrievalCandidate] = []
        intra_duplicates = 0

        for (_, _), group in grouped.items():
            # Sort by original_rank asc, score desc, chunk_id asc so rank ties resolve deterministically
            group_sorted = sorted(group, key=lambda x: (x.original_rank, -x.original_score, x.chunk_id))
            seen_chunks: set[tuple[str, str, int, str]] = set()
            seen_ranks: set[int] = set()
            next_rank = 1

            for item in group_sorted:
                ckey = (item.tenant_id, item.document_id, item.document_version, item.chunk_id)
                if ckey in seen_chunks:
                    intra_duplicates += 1
                    continue
                seen_chunks.add(ckey)

                eff_rank = item.original_rank
                while eff_rank in seen_ranks or eff_rank < next_rank:
                    eff_rank = max(eff_rank + 1, next_rank)
                seen_ranks.add(eff_rank)
                next_rank = eff_rank + 1

                resolved.append(
                    item if eff_rank == item.original_rank else item.model_copy(update={"original_rank": eff_rank})
                )

        return resolved, intra_duplicates
