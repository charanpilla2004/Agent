"""Citation Extractor Collecting Claim & Inline Prose Chunk References."""
import re
from typing import Dict, List

from agents.agent_14_grounded_answer_generation.app.models.claim_models import GeneratedClaim

_INLINE_BRACKET_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")


class CitationExtractor:
    """Extracts ordered unique chunk_id references from structured claims and generated prose."""

    @staticmethod
    def extract_all(*, claims: List[GeneratedClaim], answer_text: str) -> List[str]:
        ordered: List[str] = []
        seen: set[str] = set()
        for cl in claims:
            for cid in cl.citations:
                if cid and cid not in seen:
                    seen.add(cid)
                    ordered.append(cid)
        for m in _INLINE_BRACKET_RE.findall(answer_text or ""):
            if m and m not in seen:
                seen.add(m)
                ordered.append(m)
        return ordered

    @staticmethod
    def claim_citation_map(claims: List[GeneratedClaim]) -> Dict[str, List[str]]:
        mapping: Dict[str, List[str]] = {}
        for cl in claims:
            for cid in cl.citations:
                mapping.setdefault(cid, []).append(cl.claim_id)
        return mapping
