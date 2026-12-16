"""Evidence Matcher Linking Extracted Claims to Agent 13 Approved Evidence Chunks."""
import re
from typing import Dict, List, Set

from agents.agent_14_grounded_answer_generation.app.models.request_models import ContextEvidenceItemInput

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "are", "was", "were", "have", "has",
    "from", "under", "into", "their", "our", "must", "may", "can", "will", "per", "not",
}


def _terms(text: str) -> Set[str]:
    return {w.lower() for w in re.findall(r"[a-z0-9]+", text or "") if len(w) > 1 and w.lower() not in _STOPWORDS}


class EvidenceMatcher:
    """Resolves explicit citation targets & candidate supporting chunks strictly within Agent 13 evidence."""

    @staticmethod
    def match_claim(
        *,
        claim_text: str,
        cited_chunk_ids: List[str],
        evidence_by_id: Dict[str, ContextEvidenceItemInput],
    ) -> List[ContextEvidenceItemInput]:
        matched: List[ContextEvidenceItemInput] = []
        seen: Set[str] = set()

        for cid in cited_chunk_ids:
            ev = evidence_by_id.get(cid)
            if ev is not None and cid not in seen:
                matched.append(ev)
                seen.add(cid)

        if matched:
            return matched

        # Fallback candidate matching ONLY across Agent 13 approved chunks when inline citation omitted
        c_terms = _terms(claim_text)
        if not c_terms:
            return []
        scored: List[tuple[float, ContextEvidenceItemInput]] = []
        for ev in evidence_by_id.values():
            e_terms = _terms(f"{ev.document_name or ''} {ev.section or ''} {ev.text}")
            ov = len(c_terms & e_terms) / max(1, len(c_terms))
            if ov >= 0.35:
                scored.append((ov, ev))
        scored.sort(key=lambda x: -x[0])
        return [ev for _, ev in scored[:3]]
