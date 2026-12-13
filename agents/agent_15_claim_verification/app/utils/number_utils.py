"""Decimal-Safe Financial, Percentage, Multiplier, Range & Duration Parsing Utilities."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
from typing import List, Optional

_QUANTITY_RE = re.compile(
    r"(?P<neg>-|\()?\s*(?P<curr1>INR|USD|EUR|GBP|Rs\.?|₹|\$|€)?\s*"
    r"(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?:\s*(?P<mult>thousands?|k|lakhs?|millions?|m|crores?|billions?|b))?"
    r"(?:\s*(?P<pct>%|percent(?:age)?(?:\s+points?)?)|(?:\s*(?P<unit>days?|weeks?|months?|years?|hrs?|hours?|INR|USD|EUR|GBP|Rs\.?)))?"
    r"(?P<close_neg>\))?",
    re.IGNORECASE,
)

_MULT_FACTORS = {
    "k": Decimal("1000"),
    "thousand": Decimal("1000"),
    "thousands": Decimal("1000"),
    "lakh": Decimal("100000"),
    "lakhs": Decimal("100000"),
    "m": Decimal("1000000"),
    "million": Decimal("1000000"),
    "millions": Decimal("1000000"),
    "crore": Decimal("10000000"),
    "crores": Decimal("10000000"),
    "b": Decimal("1000000000"),
    "billion": Decimal("1000000000"),
    "billions": Decimal("1000000000"),
}


@dataclass(frozen=True)
class ParsedQuantity:
    raw: str
    value: Decimal
    currency: Optional[str]
    unit: Optional[str]
    is_percentage: bool
    is_percentage_point: bool


def normalize_currency(raw_curr: Optional[str]) -> Optional[str]:
    if not raw_curr:
        return None
    u = raw_curr.strip().upper().rstrip(".")
    if u in ("₹", "RS", "INR"):
        return "INR"
    if u in ("$", "USD"):
        return "USD"
    if u in ("€", "EUR"):
        return "EUR"
    if u in ("£", "GBP"):
        return "GBP"
    return u


def normalize_duration_unit(unit: Optional[str]) -> Optional[str]:
    if not unit:
        return None
    u = unit.strip().lower().rstrip("s")
    if u in ("day", "week", "month", "year", "hr", "hour"):
        return u
    return None


def extract_quantities(text: str) -> List[ParsedQuantity]:
    """Extracts exact Decimal numbers, currencies, percentages, percentage points, and multipliers."""
    cleaned = re.sub(r"\[[A-Za-z0-9_.:-]+\]", "", text or "")
    out: List[ParsedQuantity] = []
    for m in _QUANTITY_RE.finditer(cleaned):
        num_raw = (m.group("num") or "").replace(",", "")
        try:
            val = Decimal(num_raw)
        except InvalidOperation:
            continue
        if m.group("neg") == "-" or (m.group("neg") == "(" and m.group("close_neg") == ")"):
            val = -val

        mult_key = (m.group("mult") or "").strip().lower()
        if mult_key in _MULT_FACTORS:
            val *= _MULT_FACTORS[mult_key]

        curr = normalize_currency(m.group("curr1"))
        unit_raw = m.group("unit")
        if curr is None and unit_raw:
            maybe_c = normalize_currency(unit_raw)
            if maybe_c in ("INR", "USD", "EUR", "GBP"):
                curr = maybe_c
                unit_raw = None

        pct_raw = (m.group("pct") or "").strip().lower()
        is_pct = bool(pct_raw)
        is_pp = "point" in pct_raw
        dur_u = normalize_duration_unit(unit_raw)
        if dur_u == "week":
            val *= Decimal("7")
            dur_u = "day"
        elif dur_u == "month":
            val *= Decimal("30")
            dur_u = "day"
        elif dur_u == "year":
            val *= Decimal("365")
            dur_u = "day"
        elif dur_u in ("hr", "hour"):
            val = val / Decimal("24")
            dur_u = "day"

        out.append(
            ParsedQuantity(
                raw=m.group(0).strip(),
                value=val.normalize(),
                currency=curr,
                unit=dur_u,
                is_percentage=is_pct,
                is_percentage_point=is_pp,
            )
        )
    return out
