"""Task 2A: Citation Mapping Linking Extracted Claims to Citation Tags & Evidence Chunks."""
import re
from typing import Dict, List

from agents.agent_15_claim_verification.app.api.schemas.claim import ExtractedClaim
from agents.agent_15_claim_verification.app.api.schemas.request import CitationRefInput

_INLINE_TAG_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")


class CitationMapper:
    """Resolves explicit inline tags & structured CitationRefInput objects into target chunk_ids."""

    @staticmethod
    def extract_tags_from_text(text: str) -> List[str]:
        return list(dict.fromkeys(_INLINE_TAG_RE.findall(text or "")))

    @staticmethod
    def resolve_claim_chunk_targets(
        *,
        claim: ExtractedClaim,
        citation_refs: List[CitationRefInput],
        known_chunk_ids: set[str],
    ) -> List[str]:
        cit_to_chunk: Dict[str, str] = {c.citation_id: c.chunk_id for c in citation_refs if c.citation_id and c.chunk_id}
        targets: List[str] = []
        seen: set[str] = set()

        raw_refs = list(claim.attached_citations)
        for m in _INLINE_TAG_RE.findall(claim.original_sentence):
            if m not in raw_refs:
                raw_refs.append(m)

        for ref in raw_refs:
            mapped_chunk = cit_to_chunk.get(ref) or (ref if ref in known_chunk_ids else ref)
            if mapped_chunk not in seen:
                seen.add(mapped_chunk)
                targets.append(mapped_chunk)

        return targets
