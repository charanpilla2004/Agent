"""Section 8: Contradiction & Inconsistency Detector with Deterministic Unit Normalization & Resolution Hierarchy."""
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agents.agent_12_evidence_evaluation_adaptive.app.config.policies import DEFAULT_AUTHORITY_TIERS, TenantPolicyConfig
from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    ClaimTriple,
    ContradictionRecord,
    ContradictionResolutionStatus,
    ContradictionSeverity,
    ContradictionSummary,
    PreprocessedEvidence,
)
from agents.agent_12_evidence_evaluation_adaptive.app.services.llm_judge_client import Agent12LLMJudge

# Common enterprise topics & claim extraction
_TOPIC_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("maternity_leave", re.compile(r"\bmaternity\s+leave\b", re.IGNORECASE)),
    ("paternity_leave", re.compile(r"\bpaternity\s+leave\b", re.IGNORECASE)),
    ("annual_leave", re.compile(r"\b(?:annual|earned|casual|sick|paid)\s+leave\b", re.IGNORECASE)),
    ("notice_period", re.compile(r"\bnotice\s+period\b", re.IGNORECASE)),
    ("travel_reimbursement", re.compile(r"\b(?:travel|hotel|meal|per\s*diem|expense)\s+(?:limit|allowance|cap|reimbursement)\b", re.IGNORECASE)),
    ("password_rotation", re.compile(r"\bpassword\s+(?:rotation|expiry|expiration|reset)\b", re.IGNORECASE)),
    ("severance_pay", re.compile(r"\bseverance\b", re.IGNORECASE)),
    ("working_hours", re.compile(r"\b(?:working|work)\s+hours\b", re.IGNORECASE)),
    ("eligibility_rule", re.compile(r"\b(?:eligibility|eligible|entitled|probation)\b", re.IGNORECASE)),
]

_DURATION_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(days?|weeks?|months?|years?|hrs?|hours?)\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_CURRENCY_RE = re.compile(
    r"(?:(INR|Rs\.?|₹|USD|\$|EUR|€)\s*(\d[\d,]*(?:\.\d+)?)(?:\s*(k|million|m|lakh|lakhs|crore|crores))?"
    r"|(\d[\d,]*(?:\.\d+)?)\s*(INR|USD|EUR|Rs\.?))",
    re.IGNORECASE,
)
_NEG_RE = re.compile(r"\b(?:not|never|prohibited|forbidden|cannot|no\s+longer|ineligible|excluded|disallowed|banned)\b", re.IGNORECASE)
_POS_RE = re.compile(r"\b(?:allowed|permitted|eligible|entitled|provided|grants?|receives?|approved|mandatory|required)\b", re.IGNORECASE)
_CONDITION_RE = re.compile(
    r"\b(?:for\s+(permanent|contract|full[- ]time|part[- ]time|probation|executive|intern|junior|senior)\s+employees?|"
    r"in\s+(india|us|usa|uk|eu|apac|emea|california|karnataka)|"
    r"except\s+when|unless\s+[^.,;]+|if\s+service\s+exceeds\s+\d+\s+\w+)\b",
    re.IGNORECASE,
)


def _normalize_duration_to_days(val: float, unit: str) -> float:
    u = unit.lower().rstrip("s")
    if u in ("hr", "hour"):
        return round(val / 24.0, 4)
    if u == "day":
        return round(val, 4)
    if u == "week":
        return round(val * 7.0, 4)
    if u == "month":
        return round(val * 30.0, 4)
    if u == "year":
        return round(val * 365.0, 4)
    return val


def _normalize_currency(raw_curr: str, raw_num: str, mult: Optional[str]) -> Tuple[float, str]:
    c_raw = raw_curr.strip().upper().rstrip(".")
    if c_raw in ("₹", "RS", "INR"):
        curr = "INR"
    elif c_raw in ("$", "USD"):
        curr = "USD"
    elif c_raw in ("€", "EUR"):
        curr = "EUR"
    else:
        curr = c_raw
    num = float(raw_num.replace(",", ""))
    m = (mult or "").strip().lower()
    if m == "k":
        num *= 1_000.0
    elif m in ("m", "million"):
        num *= 1_000_000.0
    elif m in ("lakh", "lakhs"):
        num *= 100_000.0
    elif m in ("crore", "crores"):
        num *= 10_000_000.0
    return round(num, 4), curr


def _parse_dt(val: Optional[str]) -> Optional[datetime]:
    if not val:
        return None
    s = str(val).strip().replace("Z", "+00:00")
    for candidate in (s, s[:10]):
        try:
            dt = datetime.fromisoformat(candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception:
            continue
    return None


def _extract_claims(chunk: PreprocessedEvidence) -> List[ClaimTriple]:
    text = chunk.normalized_text or ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) >= 8]
    claims: List[ClaimTriple] = []

    for sent in sentences:
        matched_topics = [name for name, pat in _TOPIC_PATTERNS if pat.search(sent)]
        if not matched_topics:
            continue

        cond_match = _CONDITION_RE.search(sent)
        cond_scope = cond_match.group(0).strip().lower() if cond_match else None

        polarity = "NEGATIVE" if _NEG_RE.search(sent) else ("AFFIRMATIVE" if _POS_RE.search(sent) else "STATEMENT")

        dur_match = _DURATION_RE.search(sent)
        pct_match = _PERCENT_RE.search(sent)
        cur_match = _CURRENCY_RE.search(sent)

        norm_val: Optional[float] = None
        unit_label: Optional[str] = None
        obj_val = polarity

        if dur_match:
            val = float(dur_match.group(1))
            unit = dur_match.group(2)
            norm_val = _normalize_duration_to_days(val, unit)
            unit_label = "DAYS"
            obj_val = f"{val:g} {unit} ({norm_val:g} days)"
        elif cur_match:
            if cur_match.group(1) and cur_match.group(2):
                norm_val, unit_label = _normalize_currency(cur_match.group(1), cur_match.group(2), cur_match.group(3))
            else:
                norm_val, unit_label = _normalize_currency(cur_match.group(5), cur_match.group(4), None)
            obj_val = f"{unit_label} {norm_val:g}"
        elif pct_match:
            norm_val = float(pct_match.group(1))
            unit_label = "PERCENT"
            obj_val = f"{norm_val:g}%"

        for topic in matched_topics:
            claims.append(
                ClaimTriple(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    subject=topic,
                    predicate="policy_rule",
                    object_value=obj_val,
                    normalized_numeric_value=norm_val,
                    unit_or_currency=unit_label,
                    polarity=polarity,
                    condition_scope=cond_scope,
                    effective_from=chunk.effective_from,
                    effective_to=chunk.effective_to,
                    jurisdiction=chunk.jurisdiction,
                    department=chunk.department,
                )
            )
    return claims


class ContradictionDetector:
    """Detects numeric, polarity, temporal, and cross-document contradictions and applies hierarchical resolution."""

    def __init__(self, *, llm_judge: Optional[Agent12LLMJudge] = None) -> None:
        self._llm_judge = llm_judge

    @staticmethod
    def _resolve_pair(
        a: PreprocessedEvidence,
        b: PreprocessedEvidence,
        claim_a: ClaimTriple,
        claim_b: ClaimTriple,
        policy: TenantPolicyConfig,
    ) -> Tuple[Optional[str], Optional[str], ContradictionResolutionStatus]:
        """Applies strict 7-level hierarchy to decide whether conflict resolves cleanly or stays unresolved."""
        # 1. Effective Date (newer approved policy beats older superseded policy)
        dt_a = _parse_dt(a.effective_from or a.updated_at or a.created_at)
        dt_b = _parse_dt(b.effective_from or b.updated_at or b.created_at)
        if dt_a and dt_b and abs((dt_a - dt_b).total_seconds()) > 86400:
            winner = a.chunk_id if dt_a > dt_b else b.chunk_id
            return winner, "effective_date", ContradictionResolutionStatus.RESOLVED_BY_HIERARCHY

        # 2. Jurisdiction or organizational scope specificity
        if bool(claim_a.jurisdiction) != bool(claim_b.jurisdiction):
            winner = a.chunk_id if claim_a.jurisdiction else b.chunk_id
            return winner, "jurisdiction_specificity", ContradictionResolutionStatus.RESOLVED_BY_HIERARCHY

        # 3. Exception / specific conditional scope
        if bool(claim_a.condition_scope) != bool(claim_b.condition_scope):
            winner = a.chunk_id if claim_a.condition_scope else b.chunk_id
            return winner, "exception_or_condition", ContradictionResolutionStatus.CONDITIONAL_COMPATIBLE

        # 4. Approval status (APPROVED beats DRAFT / UNAPPROVED)
        stat_a = (a.approval_status or a.document_status or "").upper()
        stat_b = (b.approval_status or b.document_status or "").upper()
        a_app = stat_a in ("APPROVED", "ACTIVE", "PUBLISHED") and not bool(a.is_draft)
        b_app = stat_b in ("APPROVED", "ACTIVE", "PUBLISHED") and not bool(b.is_draft)
        if a_app != b_app:
            winner = a.chunk_id if a_app else b.chunk_id
            return winner, "approval_status", ContradictionResolutionStatus.RESOLVED_BY_HIERARCHY

        # 5. Authority level tier (lower number = higher authority)
        tier_a = a.authority_tier if a.authority_tier is not None else policy.authority_tiers.get((a.authority_level or "UNKNOWN").upper(), DEFAULT_AUTHORITY_TIERS["UNKNOWN"])
        tier_b = b.authority_tier if b.authority_tier is not None else policy.authority_tiers.get((b.authority_level or "UNKNOWN").upper(), DEFAULT_AUTHORITY_TIERS["UNKNOWN"])
        if tier_a != tier_b:
            winner = a.chunk_id if tier_a < tier_b else b.chunk_id
            return winner, "authority_level", ContradictionResolutionStatus.RESOLVED_BY_HIERARCHY

        # 6. Document version
        ver_a = a.document_version or 0
        ver_b = b.document_version or 0
        if ver_a != ver_b and ver_a > 0 and ver_b > 0:
            winner = a.chunk_id if ver_a > ver_b else b.chunk_id
            return winner, "document_version", ContradictionResolutionStatus.RESOLVED_BY_HIERARCHY

        # 7. Supersession status
        if bool(a.superseded_by) != bool(b.superseded_by):
            winner = b.chunk_id if a.superseded_by else a.chunk_id
            return winner, "supersession_status", ContradictionResolutionStatus.RESOLVED_BY_HIERARCHY

        return None, None, ContradictionResolutionStatus.UNRESOLVED_CONFLICT

    def analyze(
        self,
        *,
        chunks: List[PreprocessedEvidence],
        policy: TenantPolicyConfig,
    ) -> ContradictionSummary:
        if len(chunks) < 2:
            return ContradictionSummary()

        chunk_map: Dict[str, PreprocessedEvidence] = {c.chunk_id: c for c in chunks}
        claims_by_topic: Dict[str, List[ClaimTriple]] = {}
        for c in chunks:
            for cl in _extract_claims(c):
                claims_by_topic.setdefault(cl.subject, []).append(cl)

        records: List[ContradictionRecord] = []
        seen_pairs: set[Tuple[str, str, str]] = set()
        crit_c = mod_c = min_c = unres_c = unres_crit_c = 0

        for topic, topic_claims in claims_by_topic.items():
            for i in range(len(topic_claims)):
                for j in range(i + 1, len(topic_claims)):
                    ca = topic_claims[i]
                    cb = topic_claims[j]
                    if ca.chunk_id == cb.chunk_id:
                        continue
                    pair_key = (min(ca.chunk_id, cb.chunk_id), max(ca.chunk_id, cb.chunk_id), topic)
                    if pair_key in seen_pairs:
                        continue

                    # Different explicit conditions or jurisdictions are compatible rules, NOT contradictions
                    if ca.condition_scope and cb.condition_scope and ca.condition_scope != cb.condition_scope:
                        continue
                    if ca.jurisdiction and cb.jurisdiction and ca.jurisdiction.lower() != cb.jurisdiction.lower():
                        continue

                    conflict_found = False
                    severity = ContradictionSeverity.MODERATE
                    reason_detail = ""

                    # A. Polarity contradiction (AFFIRMATIVE vs NEGATIVE)
                    if (
                        ca.polarity != cb.polarity
                        and {ca.polarity, cb.polarity} == {"AFFIRMATIVE", "NEGATIVE"}
                    ):
                        conflict_found = True
                        severity = ContradictionSeverity.CRITICAL
                        reason_detail = f"Polarity conflict on '{topic}': {ca.polarity} vs {cb.polarity}"

                    # B. Normalized numeric/currency/duration contradiction
                    elif (
                        ca.normalized_numeric_value is not None
                        and cb.normalized_numeric_value is not None
                        and ca.unit_or_currency == cb.unit_or_currency
                    ):
                        va = ca.normalized_numeric_value
                        vb = cb.normalized_numeric_value
                        if abs(va - vb) > max(1e-4, 0.01 * max(abs(va), abs(vb))):
                            conflict_found = True
                            ratio_diff = abs(va - vb) / max(1e-6, max(abs(va), abs(vb)))
                            severity = ContradictionSeverity.CRITICAL if ratio_diff >= 0.15 else ContradictionSeverity.MODERATE
                            reason_detail = (
                                f"Numeric discrepancy on '{topic}' ({ca.unit_or_currency}): "
                                f"{ca.object_value} vs {cb.object_value}"
                            )

                    if not conflict_found:
                        continue

                    seen_pairs.add(pair_key)
                    winner_id, criterion, res_status = self._resolve_pair(
                        chunk_map[ca.chunk_id],
                        chunk_map[cb.chunk_id],
                        ca,
                        cb,
                        policy,
                    )

                    if severity == ContradictionSeverity.CRITICAL:
                        crit_c += 1
                    elif severity == ContradictionSeverity.MODERATE:
                        mod_c += 1
                    else:
                        min_c += 1

                    if res_status == ContradictionResolutionStatus.UNRESOLVED_CONFLICT:
                        unres_c += 1
                        if severity == ContradictionSeverity.CRITICAL:
                            unres_crit_c += 1

                    records.append(
                        ContradictionRecord(
                            contradiction_id=f"CONF-{len(records) + 1:03d}",
                            chunk_id_a=ca.chunk_id,
                            chunk_id_b=cb.chunk_id,
                            document_id_a=ca.document_id,
                            document_id_b=cb.document_id,
                            topic_key=topic,
                            claim_a_summary=ca.object_value,
                            claim_b_summary=cb.object_value,
                            severity=severity,
                            resolution_status=res_status,
                            winning_chunk_id=winner_id,
                            resolution_criterion=criterion,
                            explanation=reason_detail + (f" -> resolved by {criterion}" if criterion else " -> UNRESOLVED"),
                        )
                    )

        # Consistency score: drops sharply on unresolved critical conflicts
        if unres_crit_c > 0:
            consistency = max(0.0, round(0.25 - 0.15 * (unres_crit_c - 1), 4))
        elif unres_c > 0:
            consistency = max(0.35, round(0.75 - 0.15 * unres_c, 4))
        elif crit_c > 0:
            # Resolved by newer date / higher authority -> minor residual caution
            consistency = 0.85
        elif mod_c > 0:
            consistency = 0.90
        else:
            consistency = 1.0

        return ContradictionSummary(
            total_contradictions=len(records),
            critical_count=crit_c,
            moderate_count=mod_c,
            minor_count=min_c,
            unresolved_count=unres_c,
            unresolved_critical_count=unres_crit_c,
            consistency_score=consistency,
            records=records,
        )
