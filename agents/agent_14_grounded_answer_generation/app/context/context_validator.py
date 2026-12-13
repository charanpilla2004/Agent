"""Agent 13 Context Package Integrity, Version & Sufficiency Gate Validator."""
from dataclasses import dataclass
from typing import Dict, List, Set

from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
)


@dataclass
class ContextValidationResult:
    valid: bool
    should_abstain: bool
    abstain_reason: str
    deduplicated_evidence: List[ContextEvidenceItemInput]
    warnings: List[str]
    duplicate_chunk_ids: List[str]


class ContextValidator:
    """Validates Agent 13 evidence completeness, versions, duplicates & sufficiency decisions."""

    _ABSTAIN_STATUSES = {
        "INSUFFICIENT_EVIDENCE",
        "CONTEXT_OVERFLOW",
        "SECURITY_REJECTED",
        "INVALID_INPUT",
        "ABSTAIN",
        "ESCALATE",
        "REJECT_UNAUTHORIZED",
    }

    @staticmethod
    def validate(request: Agent14GenerateRequest) -> ContextValidationResult:
        warnings: List[str] = []
        status_upper = (request.evidence_status or "").strip().upper()
        if status_upper in ContextValidator._ABSTAIN_STATUSES or not request.evidence:
            return ContextValidationResult(
                valid=True,
                should_abstain=True,
                abstain_reason=f"Insufficient verified context (upstream status='{request.evidence_status}', items={len(request.evidence)}).",
                deduplicated_evidence=[],
                warnings=warnings,
                duplicate_chunk_ids=[],
            )

        seen_chunks: Dict[str, ContextEvidenceItemInput] = {}
        dup_ids: List[str] = []
        clean_items: List[ContextEvidenceItemInput] = []

        for item in request.evidence:
            if not (item.text or "").strip():
                warnings.append(f"Empty evidence chunk '{item.chunk_id}' excluded.")
                continue
            if item.superseded:
                warnings.append(f"Superseded version marked on chunk '{item.chunk_id}' (doc={item.document_id}).")
            if item.chunk_id in seen_chunks:
                dup_ids.append(item.chunk_id)
                continue
            seen_chunks[item.chunk_id] = item
            clean_items.append(item)

        if not clean_items:
            return ContextValidationResult(
                valid=True,
                should_abstain=True,
                abstain_reason="No non-empty approved evidence remains after context integrity verification.",
                deduplicated_evidence=[],
                warnings=warnings,
                duplicate_chunk_ids=dup_ids,
            )

        return ContextValidationResult(
            valid=True,
            should_abstain=False,
            abstain_reason="",
            deduplicated_evidence=clean_items,
            warnings=warnings,
            duplicate_chunk_ids=dup_ids,
        )
