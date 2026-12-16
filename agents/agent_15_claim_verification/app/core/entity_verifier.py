"""Task 7B: Named-Entity, Alias & Subject-Object Relationship Verifier."""
import re
from typing import List, Set, Tuple

from agents.agent_15_claim_verification.app.api.schemas.claim import EntityVerificationDetail
from agents.agent_15_claim_verification.app.config import settings
from agents.agent_15_claim_verification.app.core.claim_extractor import _get_spacy_nlp
from agents.agent_15_claim_verification.app.utils.text_utils import fuzzy_ratio

_NON_ENTITY_TITLE_WORDS = {
    "The", "This", "That", "These", "Those", "Employees", "Staff", "Permanent",
    "Contract", "Standard", "Section", "Article", "Clause", "Policy", "Note",
    "However", "Except", "Unless", "Vendor", "Company", "Annual", "Paid", "Maximum",
    "Technologies", "Technology", "Tools", "Skills", "Based", "During", "Throughout",
    "His", "Her", "Their", "Its", "There", "Here", "When", "Where", "While",
    "Summary", "Overview", "Details", "Available", "Information", "Completion",
    "Certificate", "Internship", "Project", "Projects", "Built", "Designed", "Implemented",
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug",
    "Sep", "Sept", "Oct", "Nov", "Dec", "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
}
_REL_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("reports_to", re.compile(r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+)?)\s+(?i:reports\s+to)\s+([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+)?)")),
    ("approved_by", re.compile(r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+)?)\s+(?i:(?:must be\s+)?approved\s+by)\s+([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+)?)")),
    ("belongs_to", re.compile(r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+)?)\s+(?i:(?:works\s+in|belongs\s+to)\s+(?:the\s+)?)\s*([A-Z][A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+Department)?)")),
    ("acquired", re.compile(r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+)*)\s+(?i:acquired|owns|controls|manages|supervises|employs|pays|reimburses|issued)\s+([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+)*)")),
]


def _extract_entities(text: str) -> Set[str]:
    clean = re.sub(r"\[[A-Za-z0-9_.:-]+\]", "", text or "")
    ents: Set[str] = set()
    nlp = _get_spacy_nlp()
    if nlp is not None and hasattr(nlp, "pipe_names") and "ner" in nlp.pipe_names:
        try:
            doc = nlp(clean)
            for ent in doc.ents:
                if ent.label_ in ("PERSON", "ORG", "GPE", "PRODUCT", "LAW", "WORK_OF_ART"):
                    val = ent.text.strip()
                    if val and val not in _NON_ENTITY_TITLE_WORDS:
                        ents.add(val)
        except Exception:
            pass
    for m in re.findall(r"\b[A-Z][A-Za-z0-9_-]{2,}(?:\s+[A-Z][A-Za-z0-9_-]{2,})*\b", clean):
        first = m.split()[0]
        if first not in _NON_ENTITY_TITLE_WORDS and m not in _NON_ENTITY_TITLE_WORDS:
            ents.add(m.strip())
    return ents


class EntityVerifier:
    """Validates named entities, fuzzy aliases, and directed subject-object relationships against evidence."""

    @staticmethod
    def verify(*, claim_id: str, claim_text: str, evidence_texts: List[str]) -> EntityVerificationDetail:
        c_ents = _extract_entities(claim_text)
        joined_ev = " ".join(evidence_texts)
        joined_low = joined_ev.lower()
        e_ents = _extract_entities(joined_ev)

        verified: List[str] = []
        unverified: List[str] = []

        for ce in sorted(c_ents):
            if ce.lower() in joined_low:
                verified.append(ce)
                continue
            # If NER merged known entities across filler words (e.g. "Meeting Intelligence are React.js"), verify sub-entities
            cap_parts = [p for p in re.findall(r"\b[A-Z][A-Za-z0-9_.-]*\b", ce) if p not in _NON_ENTITY_TITLE_WORDS]
            if len(cap_parts) >= 2 and all(p.lower() in joined_low for p in cap_parts):
                verified.append(ce)
                continue
            best_f = max((fuzzy_ratio(ce, ee) for ee in e_ents), default=0.0)
            if best_f >= settings.ENTITY_FUZZY_THRESHOLD:
                verified.append(ce)
            else:
                unverified.append(ce)

        # Directed relationship reversal check (e.g. "Alice reports to Bob" vs "Bob reports to Alice")
        rel_mismatch = False
        for rel_name, pat in _REL_PATTERNS:
            for cm in pat.finditer(claim_text or ""):
                c_subj, c_obj = cm.group(1).strip().lower(), cm.group(2).strip().lower()
                for em in pat.finditer(joined_ev):
                    e_subj, e_obj = em.group(1).strip().lower(), em.group(2).strip().lower()
                    if c_subj == e_obj and c_obj == e_subj:
                        rel_mismatch = True
                        break

        if rel_mismatch:
            return EntityVerificationDetail(
                claim_id=claim_id,
                passed=False,
                verified_entities=verified,
                unverified_entities=unverified,
                relationship_mismatch=True,
                reason="Entity relationship direction is reversed relative to evidence.",
            )

        if unverified:
            return EntityVerificationDetail(
                claim_id=claim_id,
                passed=False,
                verified_entities=verified,
                unverified_entities=unverified,
                reason=f"Unverified entity/department reference(s): {unverified}.",
            )

        return EntityVerificationDetail(
            claim_id=claim_id,
            passed=True,
            verified_entities=verified,
            reason="Entities and relationships verified.",
        )
