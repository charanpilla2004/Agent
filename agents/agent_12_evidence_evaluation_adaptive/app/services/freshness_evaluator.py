"""Section 10: Temporal, Lifecycle & Version Freshness Evaluator."""
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from agents.agent_12_evidence_evaluation_adaptive.app.config.policies import TenantPolicyConfig
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    ChunkFreshnessAssessment,
    FreshnessEvaluationSummary,
    FreshnessStatus,
    PreprocessedEvidence,
)

_YEAR_IN_QUERY_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_HIST_PHRASE_RE = re.compile(r"\b(?:historical|previous|last\s+year|archived|old\s+version|in\s+20\d{2}|as\s+of\s+\d{4})\b", re.IGNORECASE)


def _parse_utc(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    for fmt in (None, "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y"):
        try:
            if fmt is None:
                dt = datetime.fromisoformat(s)
            else:
                dt = datetime.strptime(s[:10], fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            continue
    return None


class FreshnessEvaluator:
    """Evaluates validity windows, revocation/supersession, future-effective status, and historical query matching."""

    @staticmethod
    def _detect_target_year(query: str, reference_dt: datetime) -> Tuple[bool, Optional[int]]:
        years = [int(y) for y in _YEAR_IN_QUERY_RE.findall(query or "")]
        hist_phrase = bool(_HIST_PHRASE_RE.search(query or ""))
        past_years = [y for y in years if y < reference_dt.year]
        if past_years:
            return True, max(past_years)
        if hist_phrase:
            return True, None
        return False, None

    @staticmethod
    def evaluate(
        *,
        original_query: str,
        chunks: List[PreprocessedEvidence],
        policy: TenantPolicyConfig,
        reference_date: Optional[str] = None,
        document_metadata_map: Optional[Dict[str, Dict]] = None,
    ) -> FreshnessEvaluationSummary:
        if not chunks:
            return FreshnessEvaluationSummary()

        ref_dt = _parse_utc(reference_date) or datetime.now(timezone.utc)
        is_historical, target_year = FreshnessEvaluator._detect_target_year(original_query, ref_dt)
        doc_meta_map = document_metadata_map or {}

        assessments: List[ChunkFreshnessAssessment] = []
        exp_c = rev_c = sup_c = fut_c = stale_c = cur_c = 0

        for c in chunks:
            stat_upper = (c.document_status or c.approval_status or "").strip().upper()
            eff_from = _parse_utc(c.effective_from)
            eff_to = _parse_utc(c.effective_to)
            upd_dt = _parse_utc(c.updated_at or c.created_at or c.effective_from)

            doc_type_key = (c.document_type or "DEFAULT").strip().upper()
            max_age = policy.freshness_max_age_days.get(
                doc_type_key,
                policy.freshness_max_age_days.get("DEFAULT", 365),
            )
            age_days = int((ref_dt - upd_dt).days) if upd_dt else None

            # Check stale index metadata mismatch (vector chunk version < active document metadata version)
            doc_info = doc_meta_map.get(c.document_id, {}) or {}
            latest_ver = doc_info.get("latest_version") or doc_info.get("document_version")
            vector_stale = (
                latest_ver is not None
                and c.document_version is not None
                and int(c.document_version) < int(latest_ver)
            )

            status = FreshnessStatus.UNKNOWN
            score = 0.55
            reason = "No explicit lifecycle timestamps present"

            if bool(c.is_revoked) or stat_upper == "REVOKED":
                status = FreshnessStatus.REVOKED
                score = 0.0
                rev_c += 1
                reason = "Document is revoked"
            elif c.superseded_by or stat_upper == "SUPERSEDED" or vector_stale:
                if is_historical and target_year and eff_from and eff_from.year <= target_year and (not eff_to or eff_to.year >= target_year):
                    status = FreshnessStatus.HISTORICAL_VALID
                    score = 0.88
                    cur_c += 1
                    reason = f"Matches requested historical year {target_year}"
                else:
                    status = FreshnessStatus.SUPERSEDED
                    score = 0.20
                    sup_c += 1
                    reason = f"Superseded by {c.superseded_by or f'version {latest_ver}'}"
            elif bool(c.is_draft) or stat_upper in ("DRAFT", "UNAPPROVED"):
                status = FreshnessStatus.UNAPPROVED_DRAFT
                score = 0.25
                stale_c += 1
                reason = "Document is an unapproved draft"
            elif eff_from and eff_from > ref_dt:
                status = FreshnessStatus.FUTURE_EFFECTIVE
                score = 0.30
                fut_c += 1
                reason = f"Not effective until {eff_from.date().isoformat()}"
            elif eff_to and eff_to < ref_dt:
                if is_historical and policy.allow_expired_for_historical_queries and (
                    target_year is None or eff_to.year >= target_year
                ):
                    status = FreshnessStatus.HISTORICAL_VALID
                    score = 0.90
                    cur_c += 1
                    reason = f"Expired on {eff_to.date().isoformat()} but valid for historical query"
                else:
                    status = FreshnessStatus.EXPIRED
                    score = 0.15
                    exp_c += 1
                    reason = f"Expired on {eff_to.date().isoformat()}"
            elif age_days is not None and age_days > max_age:
                status = FreshnessStatus.STALE
                score = max(0.35, round(1.0 - (age_days - max_age) / max(1, max_age * 2), 4))
                stale_c += 1
                reason = f"Age {age_days}d exceeds {max_age}d threshold for {doc_type_key}"
            elif eff_from or upd_dt or stat_upper in ("ACTIVE", "APPROVED", "PUBLISHED"):
                status = FreshnessStatus.CURRENT
                score = 1.0 if (age_days is None or age_days <= max_age // 2) else 0.90
                cur_c += 1
                reason = "Current and within valid policy window"

            assessments.append(
                ChunkFreshnessAssessment(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    freshness_status=status,
                    freshness_score=round(score, 4),
                    document_age_days=age_days,
                    max_allowed_age_days=max_age,
                    effective_from=c.effective_from,
                    effective_to=c.effective_to,
                    superseded_by=c.superseded_by,
                    reason=reason,
                )
            )

        top_scores = sorted((a.freshness_score for a in assessments), reverse=True)[:5]
        agg_score = round(sum(top_scores) / len(top_scores), 4) if top_scores else 0.0

        return FreshnessEvaluationSummary(
            aggregate_freshness_score=agg_score,
            historical_query_detected=is_historical,
            expired_count=exp_c,
            revoked_count=rev_c,
            superseded_count=sup_c,
            future_effective_count=fut_c,
            stale_count=stale_c,
            current_count=cur_c,
            assessments=assessments,
        )
