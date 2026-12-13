"""Section 6: Evidence Coverage Evaluator — Reuses Agent 7 Decomposition & Critical-Component Gating."""
import re
from typing import Dict, List, Optional, Tuple

from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    ChunkRelevanceResult,
    ComponentCoverageItem,
    CoverageEvaluationSummary,
    PreprocessedEvidence,
    RelevanceBand,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import DecompositionComponentInput

_SPLIT_CONJ_RE = re.compile(r"\s+(?:and|vs\.?|versus|as well as)\s+", re.IGNORECASE)

_CRITICALITY_WEIGHTS: Dict[str, float] = {
    "critical": 2.0,
    "required": 1.0,
    "conditional": 1.0,
    "optional": 0.4,
}


class CoverageEvaluator:
    """Evaluates whether usable, relevant evidence covers all required & critical question components."""

    @staticmethod
    def _fallback_components(original_query: str) -> List[DecompositionComponentInput]:
        """Minimal safe fallback ONLY when Agent 7 decomposition is absent or invalid."""
        parts = [p.strip(" ?.") for p in _SPLIT_CONJ_RE.split(original_query or "") if len(p.strip()) >= 8]
        if len(parts) <= 1:
            return [
                DecompositionComponentInput(
                    component_id="COMP-1",
                    question_text=original_query.strip(),
                    criticality="critical",
                )
            ]
        return [
            DecompositionComponentInput(
                component_id=f"COMP-{idx + 1}",
                question_text=part,
                criticality="required",
            )
            for idx, part in enumerate(parts[:6])
        ]

    @staticmethod
    def resolve_components(
        original_query: str,
        components: Optional[List[DecompositionComponentInput]],
    ) -> List[DecompositionComponentInput]:
        resolved = list(components or [])
        if resolved:
            return resolved
        return CoverageEvaluator._fallback_components(original_query)

    @staticmethod
    def evaluate(
        *,
        original_query: str,
        components: Optional[List[DecompositionComponentInput]],
        chunks: List[PreprocessedEvidence],
        relevance_results: List[ChunkRelevanceResult],
    ) -> Tuple[CoverageEvaluationSummary, List[DecompositionComponentInput]]:
        resolved_components = CoverageEvaluator.resolve_components(original_query, components)

        rel_by_id: Dict[str, ChunkRelevanceResult] = {r.chunk_id: r for r in relevance_results}
        chunk_by_id: Dict[str, PreprocessedEvidence] = {c.chunk_id: c for c in chunks}

        # Filter to chunks that actually clear minimum relevance (never count irrelevant junk as coverage)
        usable_rel_ids = {
            r.chunk_id
            for r in relevance_results
            if r.relevance_band in (RelevanceBand.HIGH, RelevanceBand.MEDIUM)
            or r.calibrated_score >= settings.MEDIUM_RELEVANCE_THRESHOLD
        }

        items: List[ComponentCoverageItem] = []
        req_total = 0
        req_supported = 0
        weighted_num = 0.0
        weighted_den = 0.0
        critical_missing: List[str] = []
        missing_req: List[str] = []
        missing_texts: List[str] = []

        for comp in resolved_components:
            crit = (comp.criticality or "required").strip().lower()
            if crit not in _CRITICALITY_WEIGHTS:
                crit = "required"
            w = _CRITICALITY_WEIGHTS[crit]
            is_required = crit in ("critical", "required", "conditional")
            if is_required:
                req_total += 1
            weighted_den += w

            supporting_chunks: List[str] = []
            supporting_docs: List[str] = []
            best_score = 0.0

            for r in relevance_results:
                if r.chunk_id not in usable_rel_ids:
                    continue
                if comp.component_id in r.supported_components or len(resolved_components) == 1:
                    supporting_chunks.append(r.chunk_id)
                    cobj = chunk_by_id.get(r.chunk_id)
                    if cobj and cobj.document_id not in supporting_docs:
                        supporting_docs.append(cobj.document_id)
                    best_score = max(best_score, r.calibrated_score)

            covered = len(supporting_chunks) > 0
            if covered:
                weighted_num += w
                if is_required:
                    req_supported += 1
            else:
                if crit == "critical":
                    critical_missing.append(comp.component_id)
                if is_required:
                    missing_req.append(comp.component_id)
                    missing_texts.append(comp.question_text)

            items.append(
                ComponentCoverageItem(
                    component_id=comp.component_id,
                    question_text=comp.question_text,
                    criticality=crit,
                    covered=covered,
                    coverage_strength=round(best_score, 4),
                    supporting_chunk_ids=supporting_chunks,
                    supporting_document_ids=supporting_docs,
                    condition_satisfied=(True if comp.condition_text and covered else (False if comp.condition_text else None)),
                )
            )

        unweighted = round(req_supported / max(1, req_total), 4)
        weighted = round(weighted_num / max(1e-6, weighted_den), 4)

        # Critical components MUST NOT be masked by optional component coverage
        if critical_missing:
            weighted = min(weighted, 0.59)

        summary = CoverageEvaluationSummary(
            total_components=len(resolved_components),
            total_required_components=req_total,
            supported_required_components=req_supported,
            unweighted_coverage=unweighted,
            weighted_coverage=weighted,
            critical_components_missing=critical_missing,
            missing_required_components=missing_req,
            missing_question_texts=missing_texts,
            components=items,
        )
        return summary, resolved_components
