"""Internal Verification Domain Dataclasses for Agent 15."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from agents.agent_15_claim_verification.app.models.enums import NliLabel


@dataclass(frozen=True)
class EvidenceSpan:
    chunk_id: str
    start: int
    end: int
    excerpt: str = ""


@dataclass(frozen=True)
class NliResult:
    label: NliLabel
    entailment_prob: float
    contradiction_prob: float
    neutral_prob: float
    method: str = "hybrid_deterministic"
    reason: str = ""
    supporting_spans: List[EvidenceSpan] = field(default_factory=list)
