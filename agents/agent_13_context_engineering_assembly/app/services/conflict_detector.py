"""Section 10: Factual, Numerical, Scope, Version & Temporal Conflict Detection Service."""
import re
from typing import Dict, List, Optional, Tuple

from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    ConflictGroupRecord,
    WorkingEvidence,
)

_NUM_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(days?|weeks?|months?|years?|hrs?|hours?)\b",
    re.IGNORECASE,
)
_CUR_RE = re.compile(
    r"(?:(INR|USD|EUR|Rs\.?|₹|\$|€)\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(INR|USD|EUR|Rs\.?))",
    re.IGNORECASE,
)
_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_NEG_RE = re.compile(r"\b(?:not|never|prohibited|forbidden|cannot|ineligible|excluded)\b", re.IGNORECASE)
_POS_RE = re.compile(r"\b(?:allowed|permitted|eligible|entitled|provided|approved)\b", re.IGNORECASE)
_SCOPE_RE = re.compile(
    r"\b(?:permanent|contract|full[- ]time|part[- ]time|executive|intern|india|us|usa|uk|eu|apac|emea)\b",
    re.IGNORECASE,
)
_TOPICS: List[Tuple[str, re.Pattern[str]]] = [
    ("leave_entitlement", re.compile(r"\b(?:maternity|paternity|annual|sick|paid|emergency)\s+leave\b", re.IGNORECASE)),
    ("payment_deadline", re.compile(r"\b(?:payment|reimbursement|settlement|notice)\s*(?:deadline|period|terms|due)?\b", re.IGNORECASE)),
    ("reimbursement_limit", re.compile(r"\b(?:reimbursement|allowance|travel|hotel|meal|expense)\s*(?:limit|cap|maximum)?\b", re.IGNORECASE)),
    ("password_policy", re.compile(r"\bpassword\s+(?:rotation|expiry|reset)\b", re.IGNORECASE)),
    ("general_rule", re.compile(r"\b(?:policy|entitled|eligible|limit|fee|penalty|rate)\b", re.IGNORECASE)),
]


def _extract_signature(text: str) -> Tuple[Optional[str], Optional[float], Optional[str], str]:
    """Extracts comparable normalized value + polarity without modifying text."""
    pol = "NEGATIVE" if _NEG_RE.search(text) else ("POSITIVE" if _POS_RE.search(text) else "NEUTRAL")
    dm = _NUM_UNIT_RE.search(text)
    if dm:
        val = float(dm.group(1))
        u = dm.group(2).lower().rstrip("s")
        days = val * (7 if u == "week" else 30 if u == "month" else 365 if u == "year" else (1 / 24) if u in ("hr", "hour") else 1)
        return f"{val:g} {dm.group(2)}", round(days, 3), "DAYS", pol
    cm = _CUR_RE.search(text)
    if cm:
        raw_c = (cm.group(1) or cm.group(4) or "").upper().rstrip(".")
        curr = "INR" if raw_c in ("₹", "RS", "INR") else "USD" if raw_c in ("$", "USD") else raw_c
        num = float((cm.group(2) or cm.group(3) or "0").replace(",", ""))
        return f"{curr} {num:g}", num, curr, pol
    pm = _PCT_RE.search(text)
    if pm:
        pv = float(pm.group(1))
        return f"{pv:g}%", pv, "PERCENT", pol
    return None, None, None, pol


class ContextConflictDetector:
    """Detects contradictions while separating version/scope differences & forwarding unresolved conflicts to Agent 14."""

    @staticmethod
    def detect(evidence: List[WorkingEvidence]) -> Tuple[List[WorkingEvidence], List[ConflictGroupRecord]]:
        if len(evidence) < 2:
            return evidence, []

        sigs_by_topic: Dict[str, List[Tuple[int, str, Optional[float], Optional[str], str, Optional[str], set[str]]]] = {}
        _STOP_T = {
            "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "has", "have",
            "document", "section", "page", "domain", "type", "general", "pending", "required",
        }
        for idx, item in enumerate(evidence):
            # Evaluate the chunk's own core text (not parent-expanded surrounding context) to avoid false cross-section pairing
            txt = item.original_text or item.assembled_text or ""
            topic = "general_rule"
            for tname, tpat in _TOPICS:
                if tpat.search(txt):
                    topic = tname
                    break
            raw_v, norm_v, unit, pol = _extract_signature(txt)
            scope_m = _SCOPE_RE.search(txt)
            scope = item.jurisdiction or item.department or (scope_m.group(0).lower() if scope_m else None)
            toks = {
                w for w in re.findall(r"[a-z]{3,}", txt.lower())
                if w not in _STOP_T
            }
            if norm_v is not None or pol in ("NEGATIVE", "POSITIVE"):
                sigs_by_topic.setdefault(topic, []).append((idx, raw_v or pol, norm_v, unit, pol, scope, toks))

        conflicts: List[ConflictGroupRecord] = []
        conflict_ids_per_idx: Dict[int, List[str]] = {}
        seen_pairs: set[Tuple[int, int]] = set()
        conf_seq = 100

        for topic, entries in sigs_by_topic.items():
            for a_pos in range(len(entries)):
                for b_pos in range(a_pos + 1, len(entries)):
                    i, raw_a, val_a, unit_a, pol_a, scope_a, toks_a = entries[a_pos]
                    j, raw_b, val_b, unit_b, pol_b, scope_b, toks_b = entries[b_pos]
                    pair = (min(i, j), max(i, j))
                    if pair in seen_pairs:
                        continue
                    ea, eb = evidence[i], evidence[j]

                    # Require genuine shared subject matter before treating distinct numbers/polarities as contradictory
                    min_len = min(len(toks_a), len(toks_b))
                    topic_overlap = (len(toks_a & toks_b) / min_len) if min_len > 0 else 0.0
                    min_req_overlap = 0.50 if ea.document_id == eb.document_id else (0.30 if topic == "general_rule" else 0.20)
                    if topic_overlap < min_req_overlap:
                        continue
                    if topic == "general_rule" and ea.document_id == eb.document_id and unit_a == "DAYS" and topic_overlap < 0.70:
                        # Different roadmap milestones (e.g. 60 days vs 90 days) in the same document are not conflicts
                        continue

                    pol_diff = {pol_a, pol_b} == {"POSITIVE", "NEGATIVE"}
                    num_diff = (
                        val_a is not None
                        and val_b is not None
                        and unit_a == unit_b
                        and abs(val_a - val_b) > max(1e-4, 0.01 * max(abs(val_a), abs(val_b)))
                    )
                    if not (pol_diff or num_diff):
                        continue

                    seen_pairs.add(pair)
                    conf_seq += 1
                    cid = f"CONFLICT-{conf_seq}"

                    # Distinguish temporal/version/scope differences cleanly instead of deleting either side
                    if scope_a and scope_b and scope_a != scope_b:
                        res_status = "SCOPE_DISTINGUISHED"
                        expl = f"Different scopes ({scope_a} vs {scope_b}): {raw_a} vs {raw_b}"
                    elif (ea.document_version and eb.document_version and ea.document_version != eb.document_version) or (
                        ea.effective_from and eb.effective_from and ea.effective_from != eb.effective_from
                    ):
                        res_status = "VERSION_DISTINGUISHED"
                        expl = f"Different policy versions/dates: v{ea.document_version} ({raw_a}) vs v{eb.document_version} ({raw_b})"
                    else:
                        res_status = "UNRESOLVED"
                        expl = f"Contradictory values on '{topic}': {raw_a} vs {raw_b}"

                    conflicts.append(
                        ConflictGroupRecord(
                            conflict_id=cid,
                            topic_key=topic,
                            evidence_ids=[ea.evidence_id, eb.evidence_id],
                            document_ids=[ea.document_id, eb.document_id],
                            document_versions=[ea.document_version, eb.document_version],
                            conflicting_values=[raw_a, raw_b],
                            scope=f"{scope_a or '*'} vs {scope_b or '*'}",
                            effective_dates=[ea.effective_from, eb.effective_from],
                            resolution_status=res_status,
                            original_texts=[ea.original_text, eb.original_text],
                            explanation=expl,
                        )
                    )
                    conflict_ids_per_idx.setdefault(i, []).append(cid)
                    conflict_ids_per_idx.setdefault(j, []).append(cid)

        updated: List[WorkingEvidence] = []
        for idx, item in enumerate(evidence):
            cids = conflict_ids_per_idx.get(idx)
            if cids:
                updated.append(
                    item.model_copy(
                        update={
                            "has_conflict": True,
                            "is_protected": True,
                            "conflict_ids": list(dict.fromkeys(item.conflict_ids + cids)),
                        }
                    )
                )
            else:
                updated.append(item)

        return updated, conflicts
