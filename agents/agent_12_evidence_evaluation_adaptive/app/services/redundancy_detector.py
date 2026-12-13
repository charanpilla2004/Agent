"""Section 7: Duplicate-Heavy Retrieval & Redundancy Detector with Numerical Condition Safety."""
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    ChunkRelevanceResult,
    PreprocessedEvidence,
    RedundancySummary,
)

_NUM_UNIT_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s*(?:%|days?|weeks?|months?|years?|hrs?|hours?|usd|inr|rs\.?|clause))?\b", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"\b(?:clause|section|art\.?|article)\s*\d+(?:\.\d+)*\b", re.IGNORECASE)


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _extract_numeric_signature(text: str) -> Set[str]:
    nums = {m.strip().lower() for m in _NUM_UNIT_RE.findall(text or "")}
    clauses = {m.strip().lower() for m in _CLAUSE_RE.findall(text or "")}
    return nums | clauses


class RedundancyDetector:
    """Detects exact SHA-256 duplicates & semantic near-duplicates while preserving distinct numeric/clause facts."""

    def __init__(self, *, embedder: Optional[Any] = None) -> None:
        self._embedder = embedder

    @staticmethod
    def _semantic_sim(vec_a: Optional[List[float]], vec_b: Optional[List[float]], tokens_a: Set[str], tokens_b: Set[str]) -> float:
        if vec_a and vec_b and len(vec_a) == len(vec_b):
            va = np.asarray(vec_a, dtype=np.float32)
            vb = np.asarray(vec_b, dtype=np.float32)
            na = float(np.linalg.norm(va))
            nb = float(np.linalg.norm(vb))
            if na > 1e-8 and nb > 1e-8:
                s = float(np.dot(va, vb) / (na * nb))
                if not math.isnan(s) and not math.isinf(s):
                    return max(0.0, min(1.0, s))
        return _jaccard(tokens_a, tokens_b)

    def analyze(
        self,
        *,
        chunks: List[PreprocessedEvidence],
        relevance_results: List[ChunkRelevanceResult],
        max_chunks_per_doc: int = settings.MAX_CHUNKS_PER_DOCUMENT,
        max_selected: int = settings.MAX_EVIDENCE_FOR_GENERATION,
    ) -> Tuple[RedundancySummary, List[PreprocessedEvidence]]:
        if not chunks:
            return RedundancySummary(), []

        rel_map: Dict[str, float] = {r.chunk_id: r.calibrated_score for r in relevance_results}
        ordered = sorted(chunks, key=lambda c: rel_map.get(c.chunk_id, 0.0), reverse=True)

        # Compute embeddings once in batch if embedder available & chunks missing vectors
        if self._embedder is not None and settings.ENABLE_EMBEDDING_REDUNDANCY:
            missing = [c for c in ordered if c.embedding is None]
            if missing and hasattr(self._embedder, "embed_documents"):
                try:
                    vecs = self._embedder.embed_documents([c.normalized_text for c in missing])
                    for c, v in zip(missing, vecs):
                        c.embedding = list(v)
                except Exception:
                    pass

        seen_hashes: Dict[str, str] = {}
        retained: List[PreprocessedEvidence] = []
        dropped_ids: List[str] = []
        near_dup_clusters: List[List[str]] = []
        exact_dups = 0
        semantic_near_dups = 0
        doc_counts: Dict[str, int] = {}
        token_cache: Dict[str, Set[str]] = {
            c.chunk_id: set(re.findall(r"[a-z0-9]+", c.normalized_text.lower()))
            for c in ordered
        }
        num_cache: Dict[str, Set[str]] = {
            c.chunk_id: _extract_numeric_signature(c.normalized_text)
            for c in ordered
        }

        for cand in ordered:
            # 1. Exact duplicate by SHA-256
            if cand.content_hash in seen_hashes:
                exact_dups += 1
                dropped_ids.append(cand.chunk_id)
                continue
            seen_hashes[cand.content_hash] = cand.chunk_id

            # 2. Check near-duplicate vs retained chunks (NEVER drop if numbers/clauses/dates differ!)
            is_near_dup = False
            cand_nums = num_cache[cand.chunk_id]
            for kept in retained:
                sim = self._semantic_sim(
                    cand.embedding,
                    kept.embedding,
                    token_cache[cand.chunk_id],
                    token_cache[kept.chunk_id],
                )
                if sim >= settings.SEMANTIC_DUPLICATE_THRESHOLD:
                    kept_nums = num_cache[kept.chunk_id]
                    if cand_nums == kept_nums:
                        is_near_dup = True
                        semantic_near_dups += 1
                        near_dup_clusters.append([kept.chunk_id, cand.chunk_id])
                        break

            if is_near_dup:
                dropped_ids.append(cand.chunk_id)
                continue

            # 3. Document-level cap diversity guard (soft cap unless few documents exist)
            if doc_counts.get(cand.document_id, 0) >= max_chunks_per_doc and len(retained) >= 4:
                dropped_ids.append(cand.chunk_id)
                continue

            doc_counts[cand.document_id] = doc_counts.get(cand.document_id, 0) + 1
            retained.append(cand)
            if len(retained) >= max_selected:
                break

        unique_docs = {c.document_id for c in retained}
        unique_sections = {
            str(c.section_metadata.get("section_path") or c.section_metadata.get("section_title") or c.page_number or c.chunk_id)
            for c in retained
        }

        total_in = len(chunks)
        dup_ratio = (exact_dups + semantic_near_dups) / max(1, total_in)
        doc_div = min(1.0, len(unique_docs) / min(3, max(1, len(retained)))) if retained else 0.0
        sec_div = min(1.0, len(unique_sections) / max(1, len(retained))) if retained else 0.0
        non_dup_factor = max(0.0, 1.0 - dup_ratio)
        diversity_score = round(0.45 * doc_div + 0.30 * sec_div + 0.25 * non_dup_factor, 4)

        duplicate_heavy = (
            total_in >= 3
            and (dup_ratio >= 0.50 or len(unique_docs) == 1 and total_in >= 4)
        )

        summary = RedundancySummary(
            input_count=total_in,
            unique_count=len(retained),
            exact_duplicates_removed=exact_dups,
            semantic_near_duplicates_flagged=semantic_near_dups,
            duplicate_ratio=round(dup_ratio, 4),
            duplicate_heavy=duplicate_heavy,
            unique_document_count=len(unique_docs),
            unique_section_count=len(unique_sections),
            diversity_score=diversity_score,
            retained_chunk_ids=[c.chunk_id for c in retained],
            dropped_duplicate_ids=dropped_ids,
            near_duplicate_clusters=near_dup_clusters,
        )
        return summary, retained
