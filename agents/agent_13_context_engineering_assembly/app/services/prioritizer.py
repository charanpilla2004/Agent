"""Section 11: Multi-Factor Configurable Evidence Prioritization & Classification Service."""
import re
from typing import Dict, List

from agents.agent_13_context_engineering_assembly.app.config.settings import settings
from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    PriorityClass,
    WorkingEvidence,
)

_DEFINITION_RE = re.compile(r"\b(?:means|defined as|refers to|definition of)\b", re.IGNORECASE)
_CONDITION_RE = re.compile(r"\b(?:if|only when|eligibility|eligible|requires?|prerequisite|provided that|subject to)\b", re.IGNORECASE)
_HISTORICAL_RE = re.compile(r"\b(?:historical|superseded|archived|prior version|effective 201\d|effective 202[0-3])\b", re.IGNORECASE)

_AUTH_SCORES: Dict[str, float] = {
    "HIGH_OFFICIAL": 1.0,
    "STATUTORY_LAW": 1.0,
    "MEDIUM_POLICY": 0.80,
    "LOW_INFORMAL": 0.45,
    "UNAPPROVED_DRAFT": 0.15,
    "UNKNOWN": 0.50,
}


class EvidencePrioritizer:
    """Computes centralized multi-factor priority score & role classification while protecting exceptions and conflicts."""

    @staticmethod
    def _classify(item: WorkingEvidence, rank_idx: int) -> PriorityClass:
        if item.has_conflict:
            return PriorityClass.CONFLICTING
        if item.has_exception:
            return PriorityClass.EXCEPTION
        txt = item.assembled_text or ""
        if _DEFINITION_RE.search(txt):
            return PriorityClass.DEFINITION
        if _CONDITION_RE.search(txt):
            return PriorityClass.CONDITION
        if _HISTORICAL_RE.search(txt):
            return PriorityClass.HISTORICAL
        if item.relevance_score >= 0.72 and rank_idx < 3:
            return PriorityClass.PRIMARY
        if item.relevance_score >= 0.48 or item.supported_components:
            return PriorityClass.SUPPORTING
        return PriorityClass.SUPPLEMENTARY

    @staticmethod
    def prioritize(evidence: List[WorkingEvidence]) -> List[WorkingEvidence]:
        if not evidence:
            return []

        w = settings.priority_weights()
        scored_items: List[WorkingEvidence] = []

        for item in evidence:
            rel_s = max(0.0, min(1.0, item.relevance_score or item.rerank_score or item.retrieval_score or 0.5))
            cov_s = max(0.0, min(1.0, item.coverage_score or (0.85 if item.supported_components else 0.45)))
            auth_s = _AUTH_SCORES.get((item.authority_label or "UNKNOWN").upper(), 0.50)
            fresh_s = 0.85 if item.effective_from else 0.55

            # Specificity: numbers, dates, clauses, conditions make passage specific
            spec_hits = len(re.findall(r"\b(?:\d+(?:\.\d+)?|clause|section|INR|USD|%)\b", item.assembled_text or "", re.IGNORECASE))
            spec_s = min(1.0, 0.35 + 0.15 * spec_hits)

            # Completeness: longer cohesive segment or parent-expanded
            word_count = len((item.assembled_text or "").split())
            comp_s = min(1.0, max(0.25, word_count / 80.0))

            # Provenance quality
            prov_fields = [item.document_id, item.chunk_id, item.source_filename, item.page_start, item.section_path]
            prov_s = sum(1 for pf in prov_fields if pf is not None) / len(prov_fields)

            exc_s = 1.0 if item.has_exception else 0.0
            conf_s = 1.0 if item.has_conflict else 0.0

            score = (
                w["relevance"] * rel_s
                + w["coverage"] * cov_s
                + w["authority"] * auth_s
                + w["freshness"] * fresh_s
                + w["specificity"] * spec_s
                + w["completeness"] * comp_s
                + w["provenance"] * prov_s
                + w["exception"] * exc_s
                + w["conflict"] * conf_s
            )
            scored_items.append(item.model_copy(update={"priority_score": round(score, 4)}))

        scored_items.sort(key=lambda x: (-x.priority_score, x.chunk_id))
        final_items: List[WorkingEvidence] = []
        for idx, it in enumerate(scored_items):
            pclass = EvidencePrioritizer._classify(it, idx)
            protected = it.is_protected or pclass in (
                PriorityClass.EXCEPTION,
                PriorityClass.CONFLICTING,
                PriorityClass.CONDITION,
                PriorityClass.DEFINITION,
                PriorityClass.PRIMARY,
            )
            final_items.append(
                it.model_copy(
                    update={
                        "priority_class": pclass,
                        "is_protected": protected,
                    }
                )
            )
        return final_items
