"""Task 7A: Date, Fiscal-Period & Ambiguous-Date Verification Engine (Zero Guessing)."""
from datetime import datetime, timezone
import re
from typing import List, Optional, Tuple
from dateutil import parser as dateutil_parser

from agents.agent_15_claim_verification.app.api.schemas.claim import DateVerificationDetail

_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")
_MONTH_DATE_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(?:FY\s*)?((?:19|20)\d{2})\b", re.IGNORECASE)
_RELATIVE_DATE_RE = re.compile(r"\b(?:today|yesterday|tomorrow|next\s+\w+|last\s+\w+|within\s+\d+\s+(?:days?|business\s+days?))\b", re.IGNORECASE)


def _extract_dates_and_ambiguity(text: str) -> Tuple[List[str], List[str]]:
    """Extracts unambiguous normalized ISO dates & flags ambiguous DD/MM vs MM/DD dates without guessing."""
    normalized: List[str] = []
    ambiguous: List[str] = []

    for m in _ISO_DATE_RE.findall(text or ""):
        normalized.append(m)

    for m in _MONTH_DATE_RE.findall(text or ""):
        try:
            dt = dateutil_parser.parse(m)
            normalized.append(dt.date().isoformat())
        except Exception:
            pass

    for raw_match in _SLASH_DATE_RE.finditer(text or ""):
        p1, p2, yr = int(raw_match.group(1)), int(raw_match.group(2)), raw_match.group(3)
        full_yr = int(yr) + 2000 if len(yr) == 2 else int(yr)
        # If both first and second components are <= 12 and unequal, DD/MM vs MM/DD is ambiguous!
        if 1 <= p1 <= 12 and 1 <= p2 <= 12 and p1 != p2:
            ambiguous.append(raw_match.group(0))
        else:
            dayfirst = p1 > 12
            try:
                dt = dateutil_parser.parse(f"{p1}/{p2}/{full_yr}", dayfirst=dayfirst)
                normalized.append(dt.date().isoformat())
            except Exception:
                ambiguous.append(raw_match.group(0))

    return normalized, ambiguous


class DateVerifier:
    """Validates dates & periods strictly against evidence without guessing ambiguous DD/MM vs MM/DD strings."""

    @staticmethod
    def verify(*, claim_id: str, claim_text: str, evidence_texts: List[str]) -> DateVerificationDetail:
        c_dates, c_ambig = _extract_dates_and_ambiguity(claim_text)
        c_years = set(_YEAR_RE.findall(claim_text or ""))

        joined_ev = " ".join(evidence_texts)
        e_dates, e_ambig = _extract_dates_and_ambiguity(joined_ev)
        e_years = set(_YEAR_RE.findall(joined_ev))

        if c_ambig and not any(a in joined_ev for a in c_ambig):
            return DateVerificationDetail(
                claim_id=claim_id,
                passed=False,
                ambiguous_dates=c_ambig,
                reason=f"Ambiguous date format(s) {c_ambig} cannot be safely resolved.",
            )
        if c_ambig and any(a in e_ambig for a in c_ambig):
            # Both claim & evidence share identical ambiguous literal, still warn/check safely
            return DateVerificationDetail(
                claim_id=claim_id,
                passed=False,
                ambiguous_dates=c_ambig,
                reason=f"Ambiguous date '{c_ambig[0]}' requires explicit month name or ISO-8601 disambiguation.",
            )

        mismatched = [cd for cd in c_dates if cd not in e_dates]
        for cy in c_years:
            if cy not in e_years and not any(ed.startswith(cy) for ed in e_dates):
                mismatched.append(cy)

        if mismatched:
            return DateVerificationDetail(
                claim_id=claim_id,
                passed=False,
                mismatched_dates=mismatched,
                reason=f"Date or year mismatch against evidence: {mismatched}.",
            )

        return DateVerificationDetail(claim_id=claim_id, passed=True, reason="Dates verified.")
