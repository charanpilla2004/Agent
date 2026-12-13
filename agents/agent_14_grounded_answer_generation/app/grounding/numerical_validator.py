"""Section 20A: Numerical, Currency, Percentage, Date & Unit Preservation Validator."""
import re
from typing import List, Set, Tuple

_NUMBER_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")
_CURRENCY_RE = re.compile(r"\b(INR|USD|EUR|GBP|Rs\.?|₹|\$|€)\b", re.IGNORECASE)
_UNIT_RE = re.compile(r"\b(days?|weeks?|months?|years?|hrs?|hours?|%|percent)\b", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|\b(?:19|20)\d{2})\b")
_CIT_TAG_RE = re.compile(r"\[[A-Za-z0-9_.:-]+\]")


def _norm_currency(c: str) -> str:
    u = c.strip().upper().rstrip(".")
    if u in ("₹", "RS", "INR"):
        return "INR"
    if u in ("$", "USD"):
        return "USD"
    if u in ("€", "EUR"):
        return "EUR"
    return u


def _norm_unit(u: str) -> str:
    s = u.strip().lower()
    if s in ("%", "percent"):
        return "PERCENT"
    return s.rstrip("s")


class NumericalValidator:
    """Verifies no numbers, currencies, percentages, dates, or units in a claim contradict or invent evidence facts."""

    @staticmethod
    def validate_claim(*, claim_text: str, evidence_texts: List[str]) -> Tuple[bool, str]:
        if not evidence_texts:
            return False, "No supporting evidence to verify numeric facts."

        clean_claim = _CIT_TAG_RE.sub("", claim_text or "")
        joined_ev = " ".join(evidence_texts)

        # Remove numeric tokens inside citation tags like [C101] or CLM-001
        claim_nums = {n.replace(",", "") for n in _NUMBER_RE.findall(clean_claim)}
        ev_nums = {n.replace(",", "") for n in _NUMBER_RE.findall(joined_ev)}

        # Allow simple normalization such as 20.0 == 20
        ev_float_vals: Set[float] = set()
        for en in ev_nums:
            try:
                ev_float_vals.add(float(en))
            except ValueError:
                pass

        for cn in claim_nums:
            if cn in ev_nums:
                continue
            try:
                cf = float(cn)
                if any(abs(cf - ef) <= 1e-6 for ef in ev_float_vals):
                    continue
            except ValueError:
                pass
            return False, f"Numeric value '{cn}' not found in supporting evidence."

        claim_dates = set(_DATE_RE.findall(clean_claim))
        ev_dates = set(_DATE_RE.findall(joined_ev))
        for cd in claim_dates:
            if cd not in ev_dates:
                return False, f"Date '{cd}' not present in supporting evidence."

        claim_currs = {_norm_currency(c) for c in _CURRENCY_RE.findall(clean_claim)}
        ev_currs = {_norm_currency(c) for c in _CURRENCY_RE.findall(joined_ev)}
        if claim_currs and not claim_currs.issubset(ev_currs):
            return False, f"Currency mismatch: claim={sorted(claim_currs)} vs evidence={sorted(ev_currs)}."

        claim_units = {_norm_unit(u) for u in _UNIT_RE.findall(clean_claim)}
        ev_units = {_norm_unit(u) for u in _UNIT_RE.findall(joined_ev)}
        if claim_units and not claim_units.issubset(ev_units):
            return False, f"Unit mismatch: claim={sorted(claim_units)} vs evidence={sorted(ev_units)}."

        return True, "ok"
