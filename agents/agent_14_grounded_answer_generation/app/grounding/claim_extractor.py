"""Claim Extraction Service Segmenting Generated Answers & Inspecting Uncited Prose."""
import re
from typing import Dict, List

from agents.agent_14_grounded_answer_generation.app.models.claim_models import (
    ClaimGroundingStatus,
    GeneratedClaim,
)

_INLINE_CIT_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")
_NON_FACTUAL_BOILERPLATE_RE = re.compile(
    r"^(?:insufficient|no verified|based on the provided|limitations?:|note:|however, the provided|"
    r"the uploaded documents do not contain|could not be found in the uploaded documents|"
    r"your question could refer to multiple|could you clarify which|which one would you like|"
    r"#{1,4}\s+[A-Za-z0-9 &/-]{2,55}$|\*\*[A-Za-z0-9 &/-]{2,55}\*\*$)",
    re.IGNORECASE,
)


class ClaimExtractor:
    """Normalizes structured LLM claims AND extracts uncovered factual sentences from generated prose."""

    @staticmethod
    def extract(
        *,
        answer_text: str,
        raw_claims: List[Dict] | None = None,
    ) -> List[GeneratedClaim]:
        claims: List[GeneratedClaim] = []
        seen_texts: set[str] = set()

        for idx, rc in enumerate(raw_claims or [], start=1):
            if not isinstance(rc, dict):
                continue
            txt = str(rc.get("text") or "").strip()
            if not txt:
                continue
            cits = [str(c).strip() for c in (rc.get("citations") or []) if str(c).strip()]
            # Also collect inline [chunk_id] inside claim text
            for m in _INLINE_CIT_RE.findall(txt):
                if m not in cits:
                    cits.append(m)
            norm_k = re.sub(r"\s+", " ", _INLINE_CIT_RE.sub("", txt).strip().lower())
            seen_texts.add(norm_k)
            claims.append(
                GeneratedClaim(
                    claim_id=str(rc.get("claim_id") or f"CLM-{idx:03d}"),
                    text=txt,
                    citations=cits,
                    grounding_status=ClaimGroundingStatus.PENDING_VALIDATION,
                    subquestion_id=rc.get("subquestion_id"),
                )
            )

        # Independently extract factual sentences from answer prose so hidden uncited claims can't slip past
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer_text or "") if s.strip()]
        seq = len(claims)
        for sent in sents:
            if _NON_FACTUAL_BOILERPLATE_RE.search(sent):
                continue
            clean_sent = _INLINE_CIT_RE.sub("", sent).strip()
            clean_sent = re.sub(r"^(?:[-•*]|\d+[.)])\s+", "", clean_sent).strip()
            clean_sent = clean_sent.strip("*").strip()
            if len(clean_sent) < 12 or clean_sent.endswith(":"):
                continue
            norm_k = re.sub(r"\s+", " ", clean_sent.lower())
            if not norm_k or norm_k in seen_texts:
                continue
            # Avoid duplicate sentence or bullet item already covered by structured claim substring
            if any(norm_k in st or st in norm_k for st in seen_texts if len(st) >= 8):
                continue
            seq += 1
            seen_texts.add(norm_k)
            inline_cits = list(dict.fromkeys(_INLINE_CIT_RE.findall(sent)))
            claims.append(
                GeneratedClaim(
                    claim_id=f"CLM-{seq:03d}",
                    text=sent,
                    citations=inline_cits,
                    grounding_status=ClaimGroundingStatus.PENDING_VALIDATION,
                )
            )

        return claims
