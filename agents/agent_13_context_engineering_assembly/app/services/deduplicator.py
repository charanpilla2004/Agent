"""Sections 7 & 8: Deterministic Exact Deduplication & Cautious MinHash-LSH + Semantic Near-Duplicate Consolidation."""
import hashlib
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from agents.agent_13_context_engineering_assembly.app.config.settings import settings
from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    NearDuplicateClass,
    WorkingEvidence,
)

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_NEG_RE = re.compile(r"\b(?:not|never|no|except|unless|without|prohibited|forbidden|exempt|does not apply)\b", re.IGNORECASE)
_CUR_PCT_RE = re.compile(r"(?:INR|USD|EUR|Rs\.?|₹|\$|€)\s*\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s*%", re.IGNORECASE)


def _normalize_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _word_shingles(text: str, k: int = 3) -> Set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _minhash_signature(shingles: Set[str], num_perms: int = 64) -> List[int]:
    if not shingles:
        return [0] * num_perms
    sig: List[int] = []
    for seed in range(num_perms):
        min_val = None
        for sh in shingles:
            hv = int(hashlib.blake2b(f"{seed}:{sh}".encode("utf-8"), digest_size=8).hexdigest(), 16)
            if min_val is None or hv < min_val:
                min_val = hv
        sig.append(min_val or 0)
    return sig


def _cosine_sim(a: Optional[List[float]], b: Optional[List[float]]) -> Optional[float]:
    if not a or not b or len(a) != len(b):
        return None
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-8 or nb <= 1e-8:
        return None
    val = float(np.dot(va, vb) / (na * nb))
    return None if (math.isnan(val) or math.isinf(val)) else max(-1.0, min(1.0, val))


@dataclass
class DeduplicationOutcome:
    evidence: List[WorkingEvidence]
    exact_duplicates_removed: int
    near_duplicates_consolidated: int
    classifications: List[Dict[str, str]]


class ContextDeduplicationService:
    """Runs deterministic composite/SHA-256 exact deduplication followed by cautious MinHash/LSH & safety-guarded near-dup check."""

    @staticmethod
    def exact_deduplicate(evidence: List[WorkingEvidence]) -> Tuple[List[WorkingEvidence], int]:
        by_composite: Dict[Tuple[str, str, Optional[int], str], WorkingEvidence] = {}
        by_hash: Dict[str, WorkingEvidence] = {}
        ordered_unique: List[WorkingEvidence] = []
        removed = 0

        for item in evidence:
            comp_key = (item.tenant_id, item.document_id, item.document_version, item.chunk_id)
            norm_hash = hashlib.sha256(_normalize_for_hash(item.assembled_text).encode("utf-8")).hexdigest()

            existing = by_composite.get(comp_key) or by_hash.get(norm_hash)
            if existing is not None:
                removed += 1
                # Preserve all source provenance citations cleanly
                existing_cit_ids = {c.citation_id for c in existing.consolidated_citations}
                for cit in item.consolidated_citations:
                    if cit.citation_id not in existing_cit_ids:
                        existing.consolidated_citations.append(cit)
                        existing_cit_ids.add(cit.citation_id)
                for sc in item.supported_components:
                    if sc not in existing.supported_components:
                        existing.supported_components.append(sc)
                # Keep higher authority / higher score record's priority annotations
                if item.relevance_score > existing.relevance_score:
                    existing.relevance_score = item.relevance_score
                continue

            by_composite[comp_key] = item
            by_hash[norm_hash] = item
            ordered_unique.append(item)

        return ordered_unique, removed

    @staticmethod
    def _classify_pair(a: WorkingEvidence, b: WorkingEvidence, jaccard: float, cosine: Optional[float]) -> NearDuplicateClass:
        if a.document_version != b.document_version and a.document_id == b.document_id:
            return NearDuplicateClass.DIFFERENT_VERSION
        if (a.jurisdiction and b.jurisdiction and a.jurisdiction.lower() != b.jurisdiction.lower()) or (
            a.department and b.department and a.department.lower() != b.department.lower()
        ):
            return NearDuplicateClass.DIFFERENT_SCOPE
        if a.authority_tier != b.authority_tier and a.authority_tier is not None and b.authority_tier is not None:
            return NearDuplicateClass.SIMILAR_BUT_DISTINCT

        nums_a = _NUM_RE.findall(a.assembled_text)
        nums_b = _NUM_RE.findall(b.assembled_text)
        cur_a = [x.lower() for x in _CUR_PCT_RE.findall(a.assembled_text)]
        cur_b = [x.lower() for x in _CUR_PCT_RE.findall(b.assembled_text)]
        neg_a = {w.lower() for w in _NEG_RE.findall(a.assembled_text)}
        neg_b = {w.lower() for w in _NEG_RE.findall(b.assembled_text)}

        if nums_a != nums_b or cur_a != cur_b or neg_a != neg_b:
            return NearDuplicateClass.CONTRADICTORY

        if (a.effective_from != b.effective_from) or (a.effective_until != b.effective_until):
            return NearDuplicateClass.SIMILAR_BUT_DISTINCT

        sim_high = jaccard >= settings.NEAR_DUPLICATE_JACCARD_THRESHOLD or (
            cosine is not None and cosine >= settings.NEAR_DUPLICATE_COSINE_THRESHOLD
        )
        if sim_high:
            return NearDuplicateClass.NEAR_IDENTICAL
        if jaccard >= 0.55:
            return NearDuplicateClass.SIMILAR_BUT_DISTINCT
        return NearDuplicateClass.UNCERTAIN

    @staticmethod
    def near_duplicate_consolidate(evidence: List[WorkingEvidence]) -> Tuple[List[WorkingEvidence], int, List[Dict[str, str]]]:
        if len(evidence) < 2:
            return evidence, 0, []

        shingles_map: Dict[str, Set[str]] = {
            e.chunk_id: _word_shingles(e.assembled_text, settings.SHINGLE_SIZE)
            for e in evidence
        }
        sig_map: Dict[str, List[int]] = {
            e.chunk_id: _minhash_signature(shingles_map[e.chunk_id], settings.MINHASH_NUM_PERMS)
            for e in evidence
        }

        # LSH 16 bands x 4 rows for sub-quadratic candidate pairs
        buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
        for idx, item in enumerate(evidence):
            sig = sig_map[item.chunk_id]
            for b_idx in range(0, len(sig), 4):
                band = (b_idx // 4, tuple(sig[b_idx : b_idx + 4]))
                buckets.setdefault(band, []).append(idx)

        candidate_pairs: Set[Tuple[int, int]] = set()
        for idxs in buckets.values():
            if len(idxs) > 1:
                for p1 in range(len(idxs)):
                    for p2 in range(p1 + 1, len(idxs)):
                        i, j = min(idxs[p1], idxs[p2]), max(idxs[p1], idxs[p2])
                        candidate_pairs.add((i, j))

        # Also compare small batches directly so short passages aren't missed by LSH
        if len(evidence) <= 25:
            for i in range(len(evidence)):
                for j in range(i + 1, len(evidence)):
                    candidate_pairs.add((i, j))

        dropped_indices: Set[int] = set()
        classifications: List[Dict[str, str]] = []
        consolidated = 0

        for i, j in sorted(candidate_pairs):
            if i in dropped_indices or j in dropped_indices:
                continue
            a = evidence[i]
            b = evidence[j]
            sa, sb = shingles_map[a.chunk_id], shingles_map[b.chunk_id]
            jac = len(sa & sb) / max(1, len(sa | sb)) if (sa or sb) else 0.0
            cos = _cosine_sim(a.embedding, b.embedding)
            if jac < 0.45 and (cos is None or cos < 0.80):
                continue

            cls_label = ContextDeduplicationService._classify_pair(a, b, jac, cos)
            classifications.append(
                {"chunk_a": a.chunk_id, "chunk_b": b.chunk_id, "classification": cls_label.value}
            )

            # NEVER consolidate unless verified NEAR_IDENTICAL with identical numbers, negations, dates & scopes
            if cls_label == NearDuplicateClass.NEAR_IDENTICAL:
                keep, drop_idx = (a, j) if (a.relevance_score >= b.relevance_score) else (b, i)
                dropped = evidence[drop_idx]
                dropped_indices.add(drop_idx)
                consolidated += 1
                kept_cits = {c.citation_id for c in keep.consolidated_citations}
                for cit in dropped.consolidated_citations:
                    if cit.citation_id not in kept_cits:
                        keep.consolidated_citations.append(cit)
                        kept_cits.add(cit.citation_id)

        retained = [e for idx, e in enumerate(evidence) if idx not in dropped_indices]
        return retained, consolidated, classifications
