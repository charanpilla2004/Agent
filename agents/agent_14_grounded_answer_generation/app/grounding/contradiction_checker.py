"""Section 20C & Source Conflict Preservation Checker."""
import re
from typing import Dict, List, Optional, Tuple

from agents.agent_14_grounded_answer_generation.app.models.claim_models import (
    ClaimGroundingStatus,
    GeneratedClaim,
)
from agents.agent_14_grounded_answer_generation.app.models.request_models import ContextConflictInput

_NUM_UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(days?|weeks?|months?|years?|usd|inr|%)?", re.IGNORECASE)
_TOPICS = (
    ("leave", re.compile(r"\bleave\b", re.IGNORECASE)),
    ("payment", re.compile(r"\b(?:payment|invoice|reimbursement|settlement)\b", re.IGNORECASE)),
    ("notice", re.compile(r"\bnotice\s+period\b", re.IGNORECASE)),
)


class ContradictionChecker:
    """Checks intra-answer claim consistency & ensures unresolved source conflicts are acknowledged."""

    @staticmethod
    def check_consistency(
        *,
        claims: List[GeneratedClaim],
        answer_text: str,
        source_conflicts: List[ContextConflictInput],
    ) -> Tuple[bool, List[str]]:
        issues: List[str] = []

        # 1. Check intra-answer contradictory claims on identical subject
        topic_nums: Dict[str, List[Tuple[str, Optional[float]]]] = {}
        for cl in claims:
            if cl.grounding_status == ClaimGroundingStatus.CONTRADICTED:
                issues.append(f"Claim '{cl.claim_id}' contradicts source evidence.")
            clean = re.sub(r"\[[A-Za-z0-9_.:-]+\]", "", cl.text)
            for tname, tpat in _TOPICS:
                if tpat.search(clean):
                    m = _NUM_UNIT_RE.search(clean)
                    if m:
                        try:
                            val = float(m.group(1))
                            topic_nums.setdefault(tname, []).append((cl.claim_id, val))
                        except ValueError:
                            pass

        for tname, vals in topic_nums.items():
            # Only flag intra-answer numeric inconsistency if same answer has different numbers WITHOUT citing a conflict/comparison
            distinct = {v for _, v in vals if v is not None}
            if len(distinct) > 1 and not source_conflicts and not re.search(r"\b(?:vs\.?|versus|compare|difference|permanent|contract)\b", answer_text or "", re.IGNORECASE):
                issues.append(f"Internal numeric inconsistency on topic '{tname}': {sorted(distinct)}.")

        # 2. If Agent 13 forwarded unresolved conflicts, verify the answer doesn't silently hide disagreement
        unresolved = [c for c in source_conflicts if c.resolution_status == "UNRESOLVED"]
        if unresolved:
            low_ans = (answer_text or "").lower()
            mentions_conflict = any(
                w in low_ans for w in ("conflict", "disagree", "discrepancy", "differ", "both", "however", "whereas", "vs")
            )
            if not mentions_conflict:
                issues.append(
                    f"Unresolved source conflict ({unresolved[0].conflict_id}) was not disclosed in the generated answer."
                )

        return len(issues) == 0, issues
