"""Synonyms, Acronyms, Domain Dictionaries & Identifier-Safe Fuzzy Matching."""
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from agents.agent_09_sparse_retrieval.app.core.config import settings

_GLOBAL_SYNONYMS: Dict[str, List[str]] = {
    "leave": ["time off", "pto", "absence"],
    "salary": ["compensation", "pay", "remuneration"],
    "termination": ["separation", "offboarding"],
    "invoice": ["bill", "billing statement"],
    "reimbursement": ["expense claim", "refund"],
}

_GLOBAL_ACRONYMS: Dict[str, List[str]] = {
    "PTO": ["paid time off"],
    "NDA": ["non-disclosure agreement"],
    "MFA": ["multi-factor authentication"],
    "SLA": ["service level agreement"],
    "HR": ["human resources"],
    "API": ["application programming interface"],
    "ATS": ["applicant tracking system", "automatic transfer switch"],  # intentionally ambiguous example
}

_DOMAIN_TERMINOLOGIES: Dict[str, Dict[str, List[str]]] = {
    "HR": {"appraisal": ["performance review", "evaluation"], "onboarding": ["induction", "joining"]},
    "FINANCE": {"ebitda": ["operating earnings"], "gst": ["goods and services tax"]},
    "LEGAL": {"indemnity": ["liability protection"], "breach": ["violation", "default"]},
    "HEALTHCARE": {"hipaa": ["health insurance portability"], "ehr": ["electronic health record"]},
    "TECHNOLOGY": {"rbac": ["role-based access control"], "latency": ["response time"]},
}


def damerau_levenshtein(a: str, b: str) -> int:
    """Computes exact Damerau-Levenshtein edit distance supporting adjacent transpositions."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + cost)
    return d[la][lb]


@dataclass
class TerminologyExpansionResult:
    original_terms: List[str]
    expanded_terms: List[str] = field(default_factory=list)
    acronym_expansions: Dict[str, List[str]] = field(default_factory=dict)
    ambiguous_acronyms: List[str] = field(default_factory=list)
    dictionary_version: str = "v1"


class TerminologyManager:
    """Versioned global/tenant/KB synonym, acronym & safe fuzzy expansion manager."""

    def __init__(
        self,
        *,
        tenant_synonyms: Optional[Dict[str, Dict[str, List[str]]]] = None,
        kb_synonyms: Optional[Dict[str, Dict[str, List[str]]]] = None,
    ):
        self.tenant_synonyms = tenant_synonyms or {}
        self.kb_synonyms = kb_synonyms or {}

    def expand_terms(
        self,
        terms: List[str],
        *,
        tenant_id: Optional[str] = None,
        kb_ids: Optional[List[str]] = None,
        domain: Optional[str] = None,
        protected_identifiers: Optional[Iterable[str]] = None,
    ) -> TerminologyExpansionResult:
        protected = {p.lower() for p in (protected_identifiers or [])}
        dom_map = _DOMAIN_TERMINOLOGIES.get((domain or "").upper(), {})
        ten_map = self.tenant_synonyms.get(tenant_id or "", {})

        expanded: set[str] = set()
        acr_map: Dict[str, List[str]] = {}
        ambiguous: List[str] = []

        for tok in terms:
            low = tok.lower()
            if low in protected:
                continue

            # Acronyms (case-insensitive check against curated map)
            up = tok.upper()
            if up in _GLOBAL_ACRONYMS:
                forms = _GLOBAL_ACRONYMS[up]
                acr_map[up] = list(forms)
                if len(forms) > 1:
                    ambiguous.append(up)
                else:
                    expanded.update(forms)

            # Controlled global + domain + tenant + KB dictionaries
            for source in (_GLOBAL_SYNONYMS, dom_map, ten_map):
                if low in source:
                    expanded.update(source[low])
            for kb in kb_ids or []:
                kb_map = self.kb_synonyms.get(kb, {})
                if low in kb_map:
                    expanded.update(kb_map[low])

        # Preserve original terms cleanly, exclude duplicates
        clean_expanded = [t for t in sorted(expanded) if t.lower() not in {o.lower() for o in terms}]
        return TerminologyExpansionResult(
            original_terms=list(terms),
            expanded_terms=clean_expanded,
            acronym_expansions=acr_map,
            ambiguous_acronyms=sorted(set(ambiguous)),
        )

    @staticmethod
    def find_fuzzy_matches(
        query_term: str,
        vocabulary: Iterable[str],
        *,
        protected_terms: Optional[Iterable[str]] = None,
        max_edit_distance: Optional[int] = None,
    ) -> List[str]:
        """Selective fuzzy matching strictly disabled for numbers, short terms & identifiers."""
        low = query_term.strip().lower()
        protected = {p.lower() for p in (protected_terms or [])}
        max_ed = settings.FUZZY_MAX_EDIT_DISTANCE if max_edit_distance is None else max_edit_distance

        if (
            max_ed <= 0
            or low in protected
            or len(low) < settings.FUZZY_MIN_TERM_LENGTH
            or any(c.isdigit() for c in low)
            or "-" in low
            or "." in low
            or "/" in low
        ):
            return []

        matches: List[str] = []
        for cand in vocabulary:
            c_low = cand.lower()
            if c_low == low or abs(len(c_low) - len(low)) > max_ed or any(ch.isdigit() for ch in c_low):
                continue
            if damerau_levenshtein(low, c_low) <= max_ed:
                matches.append(c_low)
        return matches
