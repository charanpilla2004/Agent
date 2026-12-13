"""Task 10: Evidence Conflict Detection & Authority-Policy Preservation Engine."""
from datetime import datetime, timezone
import re
from typing import Dict, List, Optional, Tuple

from agents.agent_15_claim_verification.app.api.schemas.claim import ConflictPreservationItem
from agents.agent_15_claim_verification.app.api.schemas.request import EvidenceChunkInput
from agents.agent_15_claim_verification.app.utils.number_utils import extract_quantities
from agents.agent_15_claim_verification.app.utils.text_utils import tokenize_content

_AUTHORITY_PRIORITY: Dict[str, int] = {
    "STATUTORY_LAW": 1,
    "HIGH_OFFICIAL": 2,
    "OFFICIAL_POLICY": 2,
    "MEDIUM_POLICY": 3,
    "HANDBOOK": 3,
    "LOW_INFORMAL": 4,
    "DRAFT": 6,
    "UNAPPROVED": 6,
}


def _parse_dt(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


class ConflictDetector:
    """Detects source contradictions across authorized evidence and preserves unresolved disagreements."""

    @staticmethod
    def _resolve_by_policy(a: EvidenceChunkInput, b: EvidenceChunkInput) -> Tuple[bool, Optional[str], Optional[str]]:
        # 1. Approved vs Draft
        a_draft = bool(a.is_draft) or (a.approval_status or "").upper() in ("DRAFT", "UNAPPROVED")
        b_draft = bool(b.is_draft) or (b.approval_status or "").upper() in ("DRAFT", "UNAPPROVED")
        if a_draft != b_draft:
            win = b.document_id if a_draft else a.document_id
            return True, "approval_status", win

        # 2. Active vs Expired / Superseded
        a_sup = bool(a.superseded_by) or (a.document_status or "").upper() in ("EXPIRED", "SUPERSEDED")
        b_sup = bool(b.superseded_by) or (b.document_status or "").upper() in ("EXPIRED", "SUPERSEDED")
        if a_sup != b_sup:
            win = b.document_id if a_sup else a.document_id
            return True, "lifecycle_active_vs_expired", win

        # 3. Document authority tier
        ta = a.authority_tier if a.authority_tier is not None else _AUTHORITY_PRIORITY.get((a.authority_level or "").upper(), 5)
        tb = b.authority_tier if b.authority_tier is not None else _AUTHORITY_PRIORITY.get((b.authority_level or "").upper(), 5)
        if ta != tb:
            win = a.document_id if ta < tb else b.document_id
            return True, "document_authority", win

        # 4. Effective dates when same authority & approval
        da, db = _parse_dt(a.effective_date), _parse_dt(b.effective_date)
        if da and db and abs((da - db).total_seconds()) > 86400:
            win = a.document_id if da > db else b.document_id
            return True, "effective_date", win

        # 5. Version on identical document_id
        if a.document_id == b.document_id and a.document_version and b.document_version and a.document_version != b.document_version:
            win = a.document_id if a.document_version > b.document_version else b.document_id
            return True, "document_version", win

        return False, None, None

    @staticmethod
    def detect(evidence_items: List[EvidenceChunkInput]) -> List[ConflictPreservationItem]:
        if len(evidence_items) < 2:
            return []

        conflicts: List[ConflictPreservationItem] = []
        seen_pairs: set[Tuple[str, str]] = set()
        seq = 100

        for i in range(len(evidence_items)):
            for j in range(i + 1, len(evidence_items)):
                ea, eb = evidence_items[i], evidence_items[j]
                if ea.chunk_id == eb.chunk_id:
                    continue
                pair = (min(ea.chunk_id, eb.chunk_id), max(ea.chunk_id, eb.chunk_id))
                if pair in seen_pairs:
                    continue
                # Different scopes (jurisdiction / department) do not contradict
                if ea.jurisdiction and eb.jurisdiction and ea.jurisdiction.lower() != eb.jurisdiction.lower():
                    continue
                if ea.department and eb.department and ea.department.lower() != eb.department.lower():
                    continue

                clean_a = re.sub(r"\[Document:[^\]]+\]", " ", ea.text or "")
                clean_a = re.sub(r"\blocalhost:\d+\b", " ", clean_a, flags=re.IGNORECASE)
                clean_b = re.sub(r"\[Document:[^\]]+\]", " ", eb.text or "")
                clean_b = re.sub(r"\blocalhost:\d+\b", " ", clean_b, flags=re.IGNORECASE)

                ta, tb = tokenize_content(clean_a), tokenize_content(clean_b)
                topic_overlap = len(ta & tb) / max(1, min(len(ta), len(tb))) if (ta and tb) else 0.0
                min_ov = 0.50 if ea.document_id == eb.document_id else 0.35
                if topic_overlap < min_ov:
                    continue

                qa, qb = extract_quantities(clean_a), extract_quantities(clean_b)
                diff_vals: Optional[Tuple[str, str]] = None
                for x in qa:
                    for y in qb:
                        has_unit = bool(x.currency or x.is_percentage or x.unit)
                        # Within the same document, require explicit unit/currency/% and avoid same-doc day milestones
                        if ea.document_id == eb.document_id:
                            if not has_unit:
                                continue
                            if (x.unit or "").lower().rstrip("s") == "day" and topic_overlap < 0.75:
                                continue
                        if x.currency == y.currency and x.is_percentage == y.is_percentage and x.unit == y.unit and x.value != y.value:
                            diff_vals = (x.raw, y.raw)
                            break
                    if diff_vals:
                        break

                if not diff_vals:
                    continue

                seen_pairs.add(pair)
                seq += 1
                resolved, crit, win_doc = ConflictDetector._resolve_by_policy(ea, eb)
                conflicts.append(
                    ConflictPreservationItem(
                        conflict_id=f"VER-CONF-{seq}",
                        topic="quantity_or_rule",
                        document_ids=[ea.document_id, eb.document_id],
                        conflicting_values=[diff_vals[0], diff_vals[1]],
                        resolved=resolved,
                        resolution_criterion=crit,
                        winning_document_id=win_doc,
                        explanation=(
                            f"Doc '{ea.document_id}' specifies '{diff_vals[0]}', while '{eb.document_id}' specifies '{diff_vals[1]}'."
                            + (f" Resolved by {crit} -> '{win_doc}'." if resolved else " The applicable value could not be established.")
                        ),
                    )
                )

        return conflicts
