"""Section 12: Maximum Marginal Relevance (MMR) Diversity Selector with Protected-Evidence Safeguard."""
import math
import re
from typing import Dict, List, Optional, Set

import numpy as np

from agents.agent_13_context_engineering_assembly.app.config.settings import settings
from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    PriorityClass,
    WorkingEvidence,
)


def _token_set(text: str) -> Set[str]:
    return {t.lower() for t in re.findall(r"[a-z0-9]{2,}", text or "")}


def _pair_similarity(a: WorkingEvidence, b: WorkingEvidence, tok_map: Dict[str, Set[str]]) -> float:
    if a.embedding and b.embedding and len(a.embedding) == len(b.embedding):
        va = np.asarray(a.embedding, dtype=np.float32)
        vb = np.asarray(b.embedding, dtype=np.float32)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na > 1e-8 and nb > 1e-8:
            sim = float(np.dot(va, vb) / (na * nb))
            if not math.isnan(sim) and not math.isinf(sim):
                return max(0.0, min(1.0, sim))
    ta = tok_map[a.evidence_id]
    tb = tok_map[b.evidence_id]
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class MmrSelector:
    """Applies MMR(d) = lambda*Sim(d, Q) - (1-lambda)*max_sim(d, selected) while protecting exceptions & conflicts."""

    @staticmethod
    def select(
        *,
        evidence: List[WorkingEvidence],
        enabled: bool = True,
        lam: float = settings.MMR_LAMBDA,
        max_items: int = settings.MMR_MAX_EVIDENCE,
    ) -> List[WorkingEvidence]:
        if not evidence:
            return []
        if not enabled or len(evidence) <= 2:
            return evidence[:max_items]

        lam = max(0.0, min(1.0, lam))
        tok_map: Dict[str, Set[str]] = {e.evidence_id: _token_set(e.assembled_text) for e in evidence}

        # 1. Always lock protected items (exceptions, conflicts, critical conditions, definitions)
        protected: List[WorkingEvidence] = []
        pool: List[WorkingEvidence] = []
        for e in evidence:
            if e.has_exception or e.has_conflict or e.priority_class in (
                PriorityClass.EXCEPTION,
                PriorityClass.CONFLICTING,
                PriorityClass.CONDITION,
                PriorityClass.DEFINITION,
            ):
                protected.append(e)
            else:
                pool.append(e)

        selected: List[WorkingEvidence] = list(protected[:max_items])
        if len(selected) >= max_items:
            return selected[:max_items]

        remaining = list(pool)
        # Seed with top prioritized non-protected candidate if selected is empty
        if not selected and remaining:
            remaining.sort(key=lambda x: (-x.priority_score, x.chunk_id))
            selected.append(remaining.pop(0))

        while remaining and len(selected) < max_items:
            best_idx = 0
            best_mmr = -1e9
            best_cid = ""

            for idx, cand in enumerate(remaining):
                q_sim = cand.priority_score
                max_sel_sim = max(
                    (_pair_similarity(cand, sel, tok_map) for sel in selected),
                    default=0.0,
                )
                mmr_val = lam * q_sim - (1.0 - lam) * max_sel_sim
                # Deterministic tie-breaking by chunk_id ascending
                if (mmr_val > best_mmr + 1e-9) or (abs(mmr_val - best_mmr) <= 1e-9 and (not best_cid or cand.chunk_id < best_cid)):
                    best_mmr = mmr_val
                    best_idx = idx
                    best_cid = cand.chunk_id

            selected.append(remaining.pop(best_idx))

        return selected
