"""Claim Taxonomy Classifier Across 12 Verifiable Categories."""
import re

from agents.agent_15_claim_verification.app.models.enums import ClaimType

_FIN_RE = re.compile(r"(?:INR|USD|EUR|GBP|Rs\.?|₹|\$|€)\s*\d|\b(?:salary|penalty|fee|revenue|reimbursement|cap|cost|price|budget)\b", re.IGNORECASE)
_PCT_RE = re.compile(r"\d+(?:\.\d+)?\s*%|\bpercentage(?:\s+points?)?\b", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|\b(?:19|20)\d{2}\b|january|february|march|april|may|june|july|august|september|october|november|december)\b", re.IGNORECASE)
_NEG_RE = re.compile(r"\b(?:not|never|no|cannot|prohibited|forbidden|ineligible|exempt|does not apply)\b", re.IGNORECASE)
_COND_RE = re.compile(r"\b(?:if|only if|unless|except|provided that|subject to)\b", re.IGNORECASE)
_COMP_RE = re.compile(r"\b(?:more than|less than|greater|higher|lower|compared to|whereas|vs\.?|versus)\b", re.IGNORECASE)
_CAUS_RE = re.compile(r"\b(?:because|therefore|due to|results in|causes|consequently)\b", re.IGNORECASE)
_PROC_RE = re.compile(r"\b(?:step|submit|approve|approval|must first|follow|process|procedure)\b", re.IGNORECASE)
_TEMP_RE = re.compile(r"\b(?:within\s+\d+|effective|expires?|prior to|before|after\s+\d+)\b", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


class ClaimClassifier:
    """Deterministic multi-signal classifier mapping factual claims into ClaimType categories."""

    @staticmethod
    def classify(claim_text: str) -> ClaimType:
        t = claim_text or ""
        if _PCT_RE.search(t):
            return ClaimType.PERCENTAGE
        if _FIN_RE.search(t):
            return ClaimType.FINANCIAL
        if _DATE_RE.search(t):
            return ClaimType.DATE
        if _NEG_RE.search(t):
            return ClaimType.NEGATIVE
        if _COND_RE.search(t):
            return ClaimType.CONDITIONAL
        if _COMP_RE.search(t):
            return ClaimType.COMPARATIVE
        if _CAUS_RE.search(t):
            return ClaimType.CAUSAL
        if _TEMP_RE.search(t):
            return ClaimType.TEMPORAL
        if _NUM_RE.search(t):
            return ClaimType.NUMERICAL
        if _PROC_RE.search(t):
            return ClaimType.PROCEDURAL
        if re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", t):
            return ClaimType.ENTITY
        return ClaimType.INTERPRETIVE
