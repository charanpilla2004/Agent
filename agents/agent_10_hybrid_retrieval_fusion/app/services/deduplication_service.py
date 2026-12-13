"""Version- & Tenant-Aware Candidate Registry & Deduplication Service for Agent 10."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from agents.agent_10_hybrid_retrieval_fusion.app.exceptions.fusion_exceptions import FusionConflictError
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import RawRetrievalCandidate, RetrieverType


@dataclass
class MergedCandidateEntry:
    canonical_key: str
    chunk_id: str
    parent_chunk_id: Optional[str]
    document_id: str
    tenant_id: str
    knowledge_base_id: Optional[str]
    document_version: int
    chunk_version: str
    text: str
    parent_text: Optional[str]
    retrieval_sources: List[str] = field(default_factory=list)
    original_ranks: Dict[str, Optional[int]] = field(default_factory=lambda: {"dense": None, "sparse": None})
    original_scores: Dict[str, Optional[float]] = field(default_factory=lambda: {"dense": None, "sparse": None})
    query_ids: List[str] = field(default_factory=list)
    subquestion_ids: List[str] = field(default_factory=list)
    retrieval_execution_ids: List[str] = field(default_factory=list)
    hyde_assisted: bool = False
    occurrences: List[RawRetrievalCandidate] = field(default_factory=list)
    source_metadata: Dict[str, Any] = field(default_factory=dict)


class DeduplicationService:
    """Safely unifies duplicate chunks within the same (tenant, doc, version, chunk) without silent conflict merging."""

    @staticmethod
    def canonical_identity(c: RawRetrievalCandidate) -> str:
        return f"{c.tenant_id}::{c.document_id}::v{c.document_version}::{c.chunk_version}::{c.chunk_id}"

    @classmethod
    def deduplicate(
        cls,
        candidates: List[RawRetrievalCandidate],
        *,
        strict_conflict_check: bool = True,
    ) -> Tuple[Dict[str, MergedCandidateEntry], Dict[str, int]]:
        registry: Dict[str, MergedCandidateEntry] = {}
        seen_chunk_owner: Dict[str, tuple[str, str]] = {}  # chunk_id -> (tenant_id, document_id)
        duplicate_occurrences = 0

        for cand in candidates:
            # Verify chunk_id isn't silently claiming different document_id or tenant_id!
            prev_owner = seen_chunk_owner.get(cand.chunk_id)
            curr_owner = (cand.tenant_id, cand.document_id)
            if prev_owner is not None and prev_owner != curr_owner:
                if strict_conflict_check:
                    raise FusionConflictError(
                        f"Conflicting ownership for chunk_id '{cand.chunk_id}': {prev_owner} vs {curr_owner}."
                    )
            else:
                seen_chunk_owner[cand.chunk_id] = curr_owner

            ckey = cls.canonical_identity(cand)
            entry = registry.get(ckey)

            if entry is None:
                orig_ranks = {"dense": None, "sparse": None}
                orig_scores = {"dense": None, "sparse": None}
                orig_ranks[cand.retriever.value] = cand.original_rank
                orig_scores[cand.retriever.value] = cand.original_score

                registry[ckey] = MergedCandidateEntry(
                    canonical_key=ckey,
                    chunk_id=cand.chunk_id,
                    parent_chunk_id=cand.parent_chunk_id,
                    document_id=cand.document_id,
                    tenant_id=cand.tenant_id,
                    knowledge_base_id=cand.knowledge_base_id,
                    document_version=cand.document_version,
                    chunk_version=cand.chunk_version,
                    text=cand.text,
                    parent_text=cand.parent_text,
                    retrieval_sources=[cand.retriever.value],
                    original_ranks=orig_ranks,
                    original_scores=orig_scores,
                    query_ids=[cand.query_id],
                    subquestion_ids=[cand.subquestion_id] if cand.subquestion_id else [],
                    retrieval_execution_ids=[cand.retrieval_execution_id],
                    hyde_assisted=cand.is_hyde,
                    occurrences=[cand],
                    source_metadata=dict(cand.source_metadata),
                )
            else:
                duplicate_occurrences += 1
                entry.occurrences.append(cand)
                if cand.retriever.value not in entry.retrieval_sources:
                    entry.retrieval_sources.append(cand.retriever.value)

                # Track best (lowest) rank and highest score independently per retriever
                prev_rank = entry.original_ranks.get(cand.retriever.value)
                if prev_rank is None or cand.original_rank < prev_rank:
                    entry.original_ranks[cand.retriever.value] = cand.original_rank

                prev_score = entry.original_scores.get(cand.retriever.value)
                if prev_score is None or cand.original_score > prev_score:
                    entry.original_scores[cand.retriever.value] = cand.original_score

                if cand.query_id not in entry.query_ids:
                    entry.query_ids.append(cand.query_id)
                if cand.subquestion_id and cand.subquestion_id not in entry.subquestion_ids:
                    entry.subquestion_ids.append(cand.subquestion_id)
                if cand.retrieval_execution_id not in entry.retrieval_execution_ids:
                    entry.retrieval_execution_ids.append(cand.retrieval_execution_id)
                if cand.is_hyde:
                    entry.hyde_assisted = True
                if not entry.text and cand.text:
                    entry.text = cand.text
                if not entry.parent_text and cand.parent_text:
                    entry.parent_text = cand.parent_text
                if not entry.parent_chunk_id and cand.parent_chunk_id:
                    entry.parent_chunk_id = cand.parent_chunk_id
                if not entry.knowledge_base_id and cand.knowledge_base_id:
                    entry.knowledge_base_id = cand.knowledge_base_id

        dense_only = sum(1 for e in registry.values() if e.retrieval_sources == [RetrieverType.DENSE.value])
        sparse_only = sum(1 for e in registry.values() if e.retrieval_sources == [RetrieverType.SPARSE.value])
        overlap = sum(1 for e in registry.values() if len(e.retrieval_sources) >= 2)

        stats = {
            "unique_candidates": len(registry),
            "duplicate_count": duplicate_occurrences,
            "dense_only_candidates": dense_only,
            "sparse_only_candidates": sparse_only,
            "overlap_candidates": overlap,
        }
        return registry, stats
