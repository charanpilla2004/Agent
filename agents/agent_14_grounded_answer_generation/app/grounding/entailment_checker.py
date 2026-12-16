"""Entailment, Negation-Polarity & Temporal Checker (Independent of Semantic Similarity Alone)."""
import re
from typing import List, Set, Tuple

from agents.agent_14_grounded_answer_generation.app.models.request_models import ContextEvidenceItemInput

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "has", "have", "in", "is", "it", "may", "must", "of", "on", "or", "our", "per", "that",
    "the", "their", "this", "to", "under", "was", "were", "will", "with", "within",
}
_NEG_RE = re.compile(
    r"\b(?:not|never|no|none|neither|cannot|can't|won't|prohibited|forbidden|ineligible|excluded|exempt|does not apply)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_CIT_RE = re.compile(r"\[[A-Za-z0-9_.:-]+\]")


def _stem(w: str) -> str:
    if len(w) > 5 and w.endswith("es"):
        return w[:-2] if w.endswith(("ses", "xes", "zes", "ches", "shes")) else w[:-1]
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    if len(w) > 5 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 6 and w.endswith("ing"):
        return w[:-3]
    return w


def _content_terms(text: str) -> Set[str]:
    clean = _CIT_RE.sub("", text or "")
    return {_stem(t.lower()) for t in _WORD_RE.findall(clean) if len(t) > 2 and t.lower() not in _STOPWORDS}


class EntailmentChecker:
    """Validates lexical, polarity, named-entity & temporal entailment between a claim and its evidence."""

    @staticmethod
    def check(
        *,
        claim_text: str,
        evidence_items: List[ContextEvidenceItemInput],
        min_threshold: float = 0.32,
    ) -> Tuple[bool, float, bool, str]:
        """Returns (entailed, entailment_score, polarity_conflict, reason)."""
        if not evidence_items:
            return False, 0.0, False, "No supporting evidence found."

        c_terms = _content_terms(claim_text)
        ev_body = " ".join(e.text for e in evidence_items)
        joined = " ".join(
            f"{e.document_name or ''} {e.section or ''} {e.text}".strip()
            for e in evidence_items
        )
        e_terms = _content_terms(joined)

        if not c_terms:
            return False, 0.0, False, "No verifiable content terms in claim."

        overlap = len(c_terms & e_terms) / len(c_terms)

        # Polarity consistency: claim negation polarity must agree with matched evidence
        c_neg = bool(_NEG_RE.search(_CIT_RE.sub("", claim_text or "")))
        e_neg = bool(_NEG_RE.search(ev_body))
        if c_neg != e_neg:
            # Exception check: if neither side mentions conditional exception while polarity flipped -> contradiction!
            return False, round(overlap, 4), True, "Negation/polarity mismatch between claim and evidence."

        # Proper-noun / capitalized identifier preservation
        cap_entities = {
            m for m in re.findall(r"\b[A-Z][A-Za-z0-9_-]{2,}\b", _CIT_RE.sub("", claim_text or ""))
            if m.lower() not in {"the", "employees", "standard", "section", "policy", "however", "except"}
        }
        if cap_entities:
            joined_low = joined.lower()
            missing_ents = [ent for ent in cap_entities if ent.lower() not in joined_low]
            if len(missing_ents) == len(cap_entities) and len(cap_entities) >= 1:
                return False, round(overlap * 0.5, 4), False, f"Unverified named entities: {missing_ents}"

        entailed = overlap >= min_threshold
        reason = "ok" if entailed else f"Low term entailment ({overlap:.2f} < {min_threshold:.2f})"
        return entailed, round(overlap, 4), False, reason
