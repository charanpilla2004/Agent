"""Decimal-Safe Financial, Percentage, Multiplier, Range & Duration Parsing Utilities."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
from typing import List, Optional

_QUANTITY_RE = re.compile(
    r"(?:(?P<neg_paren>\()\s*(?P<neg_pminus>-)?|(?<![A-Za-z0-9-])(?P<neg_minus>-(?=[$€₹\d])))?"
    r"(?:(?P<curr1>INR|USD|EUR|GBP|Rs\.?|₹|\$|€)\s*)?"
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
        if m.group("neg_minus") == "-" or (
            m.group("neg_paren") == "(" and (m.group("close_neg") == ")" or m.group("neg_pminus") == "-")
        ):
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


def is_verified_enumeration_count(
    claim_text: str,
    evidence_text: str,
    qty: ParsedQuantity,
) -> Optional[int]:
    """Return the verified item count if `qty` equals the count of evidence-grounded listed items in `claim_text`."""
    if qty.is_percentage or qty.currency or qty.unit is not None:
        return None
    if qty.value != int(qty.value):
        return None
    cnt_val = int(qty.value)
    if not (1 <= cnt_val <= 50):
        return None

    body = re.sub(r"\[[A-Za-z0-9_.:-]+\]", "", claim_text or "")
    ev_low = (evidence_text or "").lower()
    bullets = [ln.lstrip("-•* ").strip(" .") for ln in body.splitlines() if re.match(r"^\s*[-•*]\s+", ln)]
    if len(bullets) == cnt_val:
        cand_items = bullets
    else:
        seg = body.split(":", 1)[1] if ":" in body else body
        m_list = re.search(
            r"\b(?:include|includes|are|such as|consist(?:s)? of|uses?|using|used|namely)\s+(.+)$",
            seg,
            re.IGNORECASE,
        )
        seg = m_list.group(1) if m_list else seg
        cand_items = [
            p.strip(" .:;()[]")
            for p in re.split(r",\s*(?:and\s+)?|\s+and\s+", seg.strip(" ."))
            if p.strip(" .:;()[]")
        ]

    if len(cand_items) != cnt_val:
        return None
    for it in cand_items:
        it_low = it.lower()
        if it_low in ev_low:
            continue
        toks = [w for w in re.findall(r"[a-z0-9]+", it_low) if len(w) >= 2]
        if not toks or not all(w in ev_low for w in toks):
            return None
    return cnt_val
