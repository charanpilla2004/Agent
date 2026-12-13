"""Downstream Reciprocal Rank Fusion (RRF) & Pre-Fusion Security Filtering.

Implements RRF outside Agent 06 in the downstream retrieval/ranking layer:
    RRF_score(d) = sum_i( 1 / (k + rank_i(d)) )
"""
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set


class ReciprocalRankFusion:
    """Combines ranked retrieval result lists using rank positions with tenant/ACL pre-filtering."""

    @staticmethod
    def fuse(
        ranked_lists: Sequence[Sequence[Dict[str, Any]]],
        *,
        k: int = 60,
        top_k: int = 10,
        query_labels: Optional[Sequence[str]] = None,
        allowed_tenant_id: Optional[str] = None,
        allowed_document_ids: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Deduplicates and fuses multiple ranked retrieval lists using RRF.

        Any result violating `allowed_tenant_id` or `allowed_document_ids` is excluded BEFORE fusion.
        """
        if k < 1:
            raise ValueError("RRF smoothing constant k must be >= 1.")
        if top_k < 1:
            return []

        allowed_doc_set: Optional[Set[str]] = (
            {str(d) for d in allowed_document_ids}
            if allowed_document_ids is not None
            else None
        )

        scores: Dict[str, float] = {}
        best_rank: Dict[str, int] = {}
        best_raw_score: Dict[str, float] = {}
        matched_queries: Dict[str, List[str]] = {}
        per_query_ranks: Dict[str, Dict[str, int]] = {}
        canonical_items: Dict[str, Dict[str, Any]] = {}

        for list_idx, result_list in enumerate(ranked_lists):
            if not result_list:
                continue
            q_label = (
                query_labels[list_idx]
                if query_labels and list_idx < len(query_labels)
                else f"query_{list_idx + 1}"
            )

            seen_in_this_list: Set[str] = set()
            valid_rank = 0

            for item in result_list:
                if not isinstance(item, dict):
                    continue

                # Security gate: exclude unauthorized / cross-tenant items BEFORE fusion & rank assignment
                item_tenant = item.get("tenant_id") or (item.get("payload") or {}).get("tenant_id")
                if allowed_tenant_id and item_tenant and str(item_tenant) != allowed_tenant_id:
                    continue

                item_doc_id = item.get("document_id") or (item.get("payload") or {}).get("document_id")
                if allowed_doc_set is not None and item_doc_id is not None and str(item_doc_id) not in allowed_doc_set:
                    continue

                chunk_key = str(
                    item.get("chunk_id")
                    or item.get("element_id")
                    or item.get("point_id")
                    or item.get("id")
                    or hash(str(item.get("text") or "")[:200])
                )
                if chunk_key in seen_in_this_list:
                    continue
                seen_in_this_list.add(chunk_key)

                valid_rank += 1
                rrf_contrib = 1.0 / (k + valid_rank)
                scores[chunk_key] = scores.get(chunk_key, 0.0) + rrf_contrib

                if chunk_key not in best_rank or valid_rank < best_rank[chunk_key]:
                    best_rank[chunk_key] = valid_rank

                raw_s = float(item.get("relevance_score") or item.get("score") or 0.0)
                if chunk_key not in best_raw_score or raw_s > best_raw_score[chunk_key]:
                    best_raw_score[chunk_key] = raw_s

                matched_queries.setdefault(chunk_key, []).append(q_label)
                per_query_ranks.setdefault(chunk_key, {})[q_label] = valid_rank

                if chunk_key not in canonical_items:
                    canonical_items[chunk_key] = dict(item)

        # Deterministic tie-breaking: RRF score desc -> best rank asc -> raw score desc -> chunk_key asc
        sorted_keys = sorted(
            scores.keys(),
            key=lambda cid: (
                -round(scores[cid], 12),
                best_rank[cid],
                -round(best_raw_score[cid], 8),
                cid,
            ),
        )

        fused: List[Dict[str, Any]] = []
        for cid in sorted_keys[:top_k]:
            merged = dict(canonical_items[cid])
            merged["rrf_score"] = round(scores[cid], 6)
            merged["matched_queries"] = matched_queries[cid]
            merged["ranks_per_query"] = per_query_ranks[cid]
            merged["relevance_score"] = round(scores[cid] * 100.0, 4)
            fused.append(merged)

        return fused
