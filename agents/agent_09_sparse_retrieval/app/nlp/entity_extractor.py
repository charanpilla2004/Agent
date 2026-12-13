"""Names, Aliases, Currency Amounts & Structured Date Extractor for Agent 9."""
from dataclasses import dataclass, field
from datetime import datetime
import re
from typing import Dict, List, Optional

_SPACY_NER = None
_SPACY_NER_TRIED = False


def _get_spacy_ner():
    global _SPACY_NER, _SPACY_NER_TRIED
    if _SPACY_NER_TRIED:
        return _SPACY_NER
    _SPACY_NER_TRIED = True
    try:
        import spacy
        _SPACY_NER = spacy.load("en_core_web_sm")
    except Exception:
        _SPACY_NER = None
    return _SPACY_NER


_MULTIPLIERS = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "l": 100_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "m": 1_000_000.0,
    "million": 1_000_000.0,
    "cr": 10_000_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "b": 1_000_000_000.0,
    "billion": 1_000_000_000.0,
}

_CURRENCY_MAP = {
    "₹": "INR",
    "rs.": "INR",
    "rs": "INR",
    "inr": "INR",
    "$": "USD",
    "usd": "USD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
}

_AMOUNT_RE = re.compile(
    r"(?:(?P<pre_cur>₹|\$|€|£|INR|USD|EUR|GBP|Rs\.?)\s*(?P<amt1>\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<mult1>K|M|B|L|Cr|Lakh|Lakhs|Crore|Crores|Million|Billion)?)"
    r"|(?:(?P<amt2>\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<mult2>K|M|B|L|Cr|Lakh|Lakhs|Crore|Crores|Million|Billion)?\s*(?P<post_cur>INR|USD|EUR|GBP|Rs\.?))",
    re.IGNORECASE,
)

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})(?:T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})?)?\b")
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})([/-])(\d{1,2})\2(\d{4})\b")
_MONTH_DATE_RE = re.compile(
    r"\b(?:(?P<d1>\d{1,2})\s+(?P<m1>Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|Aug|August|Sep|Sept|September|Oct|October|Nov|November|Dec|December),?\s+(?P<y1>\d{4})"
    r"|(?P<m2>Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|Aug|August|Sep|Sept|September|Oct|October|Nov|November|Dec|December)\s+(?P<d2>\d{1,2}),?\s+(?P<y2>\d{4}))\b",
    re.IGNORECASE,
)

_MONTH_NUM = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


@dataclass(frozen=True)
class ExtractedNameEntity:
    entity_type: str
    text: str
    canonical: str


@dataclass(frozen=True)
class ExtractedAmount:
    currency: str
    amount: float
    original: str


@dataclass(frozen=True)
class ExtractedDate:
    original: str
    iso: Optional[str]
    ambiguous: bool = False
    candidate_isos: List[str] = field(default_factory=list)


@dataclass
class ExtractedEntitiesBundle:
    names: List[ExtractedNameEntity] = field(default_factory=list)
    amounts: List[ExtractedAmount] = field(default_factory=list)
    dates: List[ExtractedDate] = field(default_factory=list)


class EntityExtractor:
    """Extracts person/org names (no unsafe fuzzy merge), currency-separated amounts & structured dates."""

    @staticmethod
    def extract_names(
        text: str,
        *,
        verified_aliases: Optional[Dict[str, str]] = None,
    ) -> List[ExtractedNameEntity]:
        if not text:
            return []
        alias_map = {k.lower(): v for k, v in (verified_aliases or {}).items()}
        seen: set[tuple[str, str]] = set()
        results: List[ExtractedNameEntity] = []

        nlp = _get_spacy_ner()
        if nlp is not None:
            doc = nlp(text)
            for ent in doc.ents:
                if ent.label_ in {"PERSON", "ORG"}:
                    txt = ent.text.strip()
                    canonical = alias_map.get(txt.lower(), txt)
                    key = (ent.label_, canonical.lower())
                    if key not in seen and len(txt) >= 2:
                        seen.add(key)
                        results.append(ExtractedNameEntity(entity_type=ent.label_, text=txt, canonical=canonical))

        # Check verified alias patterns explicitly even if spaCy missed short/non-standard forms
        low_text = text.lower()
        for alias_low, canon in alias_map.items():
            if re.search(rf"\b{re.escape(alias_low)}\b", low_text):
                key = ("PERSON", canon.lower())
                if key not in seen:
                    seen.add(key)
                    results.append(ExtractedNameEntity(entity_type="PERSON", text=alias_low, canonical=canon))

        return results

    @staticmethod
    def extract_amounts(text: str) -> List[ExtractedAmount]:
        if not text:
            return []
        out: List[ExtractedAmount] = []
        for m in _AMOUNT_RE.finditer(text):
            raw_cur = (m.group("pre_cur") or m.group("post_cur") or "").strip().lower()
            raw_amt = (m.group("amt1") or m.group("amt2") or "").replace(",", "")
            raw_mult = (m.group("mult1") or m.group("mult2") or "").strip().lower()
            currency = _CURRENCY_MAP.get(raw_cur, raw_cur.upper())
            if not currency or not raw_amt:
                continue
            try:
                val = float(raw_amt) * _MULTIPLIERS.get(raw_mult, 1.0)
                out.append(ExtractedAmount(currency=currency, amount=round(val, 4), original=m.group(0).strip()))
            except ValueError:
                continue
        return out

    @staticmethod
    def extract_dates(text: str) -> List[ExtractedDate]:
        if not text:
            return []
        out: List[ExtractedDate] = []
        seen_orig: set[str] = set()

        for m in _ISO_DATE_RE.finditer(text):
            orig = m.group(0)
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            try:
                iso = datetime(y, mo, d).strftime("%Y-%m-%d")
                if orig not in seen_orig:
                    seen_orig.add(orig)
                    out.append(ExtractedDate(original=orig, iso=iso, ambiguous=False, candidate_isos=[iso]))
            except ValueError:
                continue

        for m in _MONTH_DATE_RE.finditer(text):
            orig = m.group(0)
            if orig in seen_orig:
                continue
            if m.group("y1"):
                d, mo, y = int(m.group("d1")), _MONTH_NUM[m.group("m1").lower()], int(m.group("y1"))
            else:
                d, mo, y = int(m.group("d2")), _MONTH_NUM[m.group("m2").lower()], int(m.group("y2"))
            try:
                iso = datetime(y, mo, d).strftime("%Y-%m-%d")
                seen_orig.add(orig)
                out.append(ExtractedDate(original=orig, iso=iso, ambiguous=False, candidate_isos=[iso]))
            except ValueError:
                continue

        for m in _SLASH_DATE_RE.finditer(text):
            orig = m.group(0)
            if orig in seen_orig:
                continue
            p1, p2, y = int(m.group(1)), int(m.group(3)), int(m.group(4))
            candidates: List[str] = []
            # Check DD/MM/YYYY interpretation
            if 1 <= p2 <= 12 and 1 <= p1 <= 31:
                try:
                    candidates.append(datetime(y, p2, p1).strftime("%Y-%m-%d"))
                except ValueError:
                    pass
            # Check MM/DD/YYYY interpretation
            if 1 <= p1 <= 12 and 1 <= p2 <= 31:
                try:
                    mmdd = datetime(y, p1, p2).strftime("%Y-%m-%d")
                    if mmdd not in candidates:
                        candidates.append(mmdd)
                except ValueError:
                    pass
            if not candidates:
                continue
            ambiguous = len(candidates) > 1
            seen_orig.add(orig)
            out.append(
                ExtractedDate(
                    original=orig,
                    iso=None if ambiguous else candidates[0],
                    ambiguous=ambiguous,
                    candidate_isos=candidates,
                )
            )
        return out

    @classmethod
    def extract_all(
        cls,
        text: str,
        *,
        verified_aliases: Optional[Dict[str, str]] = None,
    ) -> ExtractedEntitiesBundle:
        return ExtractedEntitiesBundle(
            names=cls.extract_names(text, verified_aliases=verified_aliases),
            amounts=cls.extract_amounts(text),
            dates=cls.extract_dates(text),
        )
