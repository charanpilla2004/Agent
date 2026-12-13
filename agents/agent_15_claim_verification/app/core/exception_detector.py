"""Task 9: Material Condition, Eligibility, Restriction & Exception Omission Detector."""
import re
from typing import List, Tuple

from agents.agent_15_claim_verification.app.api.schemas.claim import OmittedExceptionDetail
from agents.agent_15_claim_verification.app.api.schemas.request import EvidenceChunkInput
from agents.agent_15_claim_verification.app.models.enums import SeverityLevel

_CONDITION_CUES: List[Tuple[str, SeverityLevel, re.Pattern[str]]] = [
    ("EXCLUSION", SeverityLevel.CRITICAL, re.compile(r"\b(?:not\s+applicable\s+to|excluding|exempt\s+from|does\s+not\s+apply\s+to)\s+[^.;]+", re.IGNORECASE)),
    ("EXCEPTION", SeverityLevel.CRITICAL, re.compile(r"\b(?:except(?:\s+(?:when|for|during|in\s+case\s+of))?|unless)\s+[^.;]+", re.IGNORECASE)),
    ("ELIGIBILITY_CONDITION", SeverityLevel.HIGH, re.compile(r"\b(?:only\s+if|provided\s+that|subject\s+to|after\s+completion\s+of|prior\s+approval\s+required)\s*[^.;]*", re.IGNORECASE)),
    ("LIMIT_CONSTRAINT", SeverityLevel.HIGH, re.compile(r"\b(?:at\s+least|no\s+more\s+than|up\s+to)\s+\d+[^.;,]*", re.IGNORECASE)),
    ("CATEGORY_SCOPE", SeverityLevel.HIGH, re.compile(r"\bfor\s+(?:permanent|contract|full[- ]time|probation|executive)\s+employees\b", re.IGNORECASE)),
]


class ExceptionOmissionDetector:
    """Detects material eligibility, limit, exclusion & approval conditions present in evidence but omitted from claims."""

    @staticmethod
    def detect(
        *,
        claim_text: str,
        evidence_items: List[EvidenceChunkInput],
    ) -> List[OmittedExceptionDetail]:
        if not evidence_items:
            return []

        c_low = (claim_text or "").lower()
        c_tokens = set(re.findall(r"[a-z0-9]+", c_low))
        omitted: List[OmittedExceptionDetail] = []
        seen_phrases: set[str] = set()

        for ev in evidence_items:
            for exc_type, severity, pat in _CONDITION_CUES:
                for m in pat.finditer(ev.text or ""):
                    phrase = m.group(0).strip()
                    p_low = phrase.lower()
                    if p_low in seen_phrases:
                        continue
                    # Extract significant tokens (length >= 3) from condition
                    p_tokens = {w for w in re.findall(r"[a-z0-9]+", p_low) if len(w) >= 3 and w not in {"for", "the", "with", "that"}}
                    if not p_tokens:
                        continue
                    overlap = len(p_tokens & c_tokens) / len(p_tokens)
                    if overlap < 0.45:
                        seen_phrases.add(p_low)
                        omitted.append(
                            OmittedExceptionDetail(
                                chunk_id=ev.chunk_id,
                                exception_type=exc_type,
                                condition_text=phrase[:180],
                                severity=severity,
                                reason=f"Evidence contains {exc_type.lower()} '{phrase[:80]}' omitted in generated claim.",
                            )
                        )

        omitted.sort(key=lambda x: {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}.get(x.severity.value, 9))
        return omitted
