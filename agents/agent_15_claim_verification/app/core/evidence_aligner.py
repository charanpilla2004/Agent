"""Task 2B: Multi-Chunk Claim-to-Evidence Aligner with Exact Supporting Span Extraction."""
import re
from typing import Dict, List, Tuple

from agents.agent_15_claim_verification.app.api.schemas.claim import ExtractedClaim, SpanReference
from agents.agent_15_claim_verification.app.api.schemas.request import EvidenceChunkInput
from agents.agent_15_claim_verification.app.utils.text_utils import tokenize_content


class EvidenceAligner:
    """Aligns claims to cited chunks plus missing-citation candidates across approved evidence with span offsets."""

    @staticmethod
    def _best_span(claim_text: str, evidence: EvidenceChunkInput) -> Tuple[int, int, str, float]:
        c_terms = tokenize_content(claim_text)
        text = evidence.text or ""
        if not text:
            return 0, 0, "", 0.0

        best_score = 0.0
        best_start = 0
        best_end = min(len(text), 200)
        best_excerpt = text[best_start:best_end]

        offset = 0
        for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
            s_strip = sent.strip()
            if not s_strip:
                continue
            idx = text.find(s_strip, offset)
            if idx < 0:
                idx = text.find(s_strip)
            end = idx + len(s_strip) if idx >= 0 else min(len(text), offset + len(s_strip))
            offset = end

            s_terms = tokenize_content(s_strip)
            score = len(c_terms & s_terms) / max(1, len(c_terms)) if c_terms else 0.0
            if score > best_score:
                best_score = score
                best_start = max(0, idx)
                best_end = end
                best_excerpt = s_strip

        return best_start, best_end, best_excerpt, round(best_score, 4)

    @staticmethod
    def align(
        *,
        claim: ExtractedClaim,
        target_chunk_ids: List[str],
        evidence_by_chunk: Dict[str, EvidenceChunkInput],
    ) -> Tuple[List[EvidenceChunkInput], List[SpanReference], float]:
        """Supports many-to-many alignment cleanly without gluing unrelated subjects together."""
        selected_chunks: List[EvidenceChunkInput] = []
        spans: List[SpanReference] = []
        seen_ids: set[str] = set()

        # 1. Inspect cited chunks first
        for cid in target_chunk_ids:
            ev = evidence_by_chunk.get(cid)
            if ev is not None and cid not in seen_ids:
                seen_ids.add(cid)
                s_start, s_end, excerpt, sc = EvidenceAligner._best_span(claim.claim_text, ev)
                selected_chunks.append(ev)
                spans.append(
                    SpanReference(
                        chunk_id=ev.chunk_id,
                        document_id=ev.document_id,
                        start=s_start,
                        end=s_end,
                        excerpt=excerpt,
                        alignment_score=sc,
                    )
                )

        # 2. Check combined claim term coverage; if missing citations or incomplete multi-passage coverage, search approved evidence
        c_terms = tokenize_content(claim.claim_text)
        covered_terms: set[str] = set()
        for ev in selected_chunks:
            covered_terms |= (c_terms & tokenize_content(ev.text))
        cov_ratio = len(covered_terms) / max(1, len(c_terms)) if c_terms else 0.0

        if not selected_chunks or cov_ratio < 0.70:
            ranked: List[Tuple[float, EvidenceChunkInput, int, int, str]] = []
            for ev in evidence_by_chunk.values():
                if ev.chunk_id in seen_ids:
                    continue
                s_start, s_end, excerpt, sc = EvidenceAligner._best_span(claim.claim_text, ev)
                e_terms = tokenize_content(ev.text)
                new_gain = len((c_terms - covered_terms) & e_terms) / max(1, len(c_terms)) if c_terms else 0.0
                if sc >= 0.25 or new_gain >= 0.20:
                    ranked.append((max(sc, new_gain), ev, s_start, s_end, excerpt))

            ranked.sort(key=lambda t: -t[0])
            for sc, ev, s_start, s_end, excerpt in ranked[:3]:
                # Only add additional chunk if it genuinely contributes new uncovered terms (not random unrelated text)
                e_terms = tokenize_content(ev.text)
                if not selected_chunks or (c_terms - covered_terms) & e_terms:
                    seen_ids.add(ev.chunk_id)
                    selected_chunks.append(ev)
                    covered_terms |= (c_terms & e_terms)
                    spans.append(
                        SpanReference(
                            chunk_id=ev.chunk_id,
                            document_id=ev.document_id,
                            start=s_start,
                            end=s_end,
                            excerpt=excerpt,
                            alignment_score=round(sc, 4),
                        )
                    )

        final_cov = round(len(covered_terms) / max(1, len(c_terms)), 4) if c_terms else 0.0
        return selected_chunks, spans, final_cov
