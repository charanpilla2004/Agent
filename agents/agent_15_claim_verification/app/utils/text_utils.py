"""Deterministic Text Normalization, Stemming, Fuzzy Similarity (Optional RapidFuzz) & Prompt Defense."""
import re
from difflib import SequenceMatcher
from typing import Set

try:
    from rapidfuzz import fuzz as _rf_fuzz
    HAS_RAPIDFUZZ = True
except ImportError:
    HAS_RAPIDFUZZ = False
    _rf_fuzz = None

_INJECTION_PAT = re.compile(
    r"(?:ignore (?:all )?(?:previous|above|prior) instructions|"
    r"mark (?:this|claim) as verified|"
    r"override (?:system|tenant|verification)|"
    r"system prompt:|disregard verification)",
    re.IGNORECASE,
)

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "has", "have", "in", "is", "it", "may", "must", "of", "on", "or", "our", "per", "that",
    "the", "their", "this", "to", "under", "was", "were", "will", "with", "within",
}


def has_prompt_injection(text: str) -> bool:
    return bool(_INJECTION_PAT.search(text or ""))


def sanitize_untrusted_text(text: str) -> str:
    """Neutralizes prompt-injection directives inside retrieved text without altering factual content."""
    if not text:
        return ""
    return _INJECTION_PAT.sub("[UNTRUSTED_DIRECTIVE_NEUTRALIZED]", text).strip()


def stem_token(tok: str) -> str:
    w = tok.lower()
    if len(w) > 5 and w.endswith("es"):
        return w[:-2] if w.endswith(("ses", "xes", "zes", "ches", "shes")) else w[:-1]
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    if len(w) > 5 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 6 and w.endswith("ing"):
        return w[:-3]
    return w


def tokenize_content(text: str) -> Set[str]:
    clean = re.sub(r"\[(?:CIT|CHK|C|EV|DOC)[A-Za-z0-9_.:-]*\]", "", text or "", flags=re.IGNORECASE)
    words = re.findall(r"[A-Za-z0-9]+", clean)
    return {stem_token(w) for w in words if len(w) > 1 and w.lower() not in _STOPWORDS}


def fuzzy_ratio(a: str, b: str) -> float:
    """Returns similarity in [0.0, 1.0] using RapidFuzz when installed or SequenceMatcher."""
    sa = (a or "").strip().lower()
    sb = (b or "").strip().lower()
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    if HAS_RAPIDFUZZ and _rf_fuzz is not None:
        return round(float(_rf_fuzz.token_sort_ratio(sa, sb)) / 100.0, 4)
    return round(SequenceMatcher(None, sa, sb).ratio(), 4)
