"""Task 6: Dedicated Deterministic Decimal Numerical, Financial, Ratio & Calculation Verifier."""
from decimal import Decimal
import re
from typing import List

from agents.agent_15_claim_verification.app.api.schemas.claim import NumericalVerificationDetail
from agents.agent_15_claim_verification.app.utils.number_utils import (
    ParsedQuantity,
    extract_quantities,
    is_verified_enumeration_count,
)

_PCT_POINT_RE = re.compile(r"\bpercentage\s+points?\b", re.IGNORECASE)
_DIR_INC_RE = re.compile(r"\b(?:increas|ris|grow|up\s+by|higher|gained?)\w*\b", re.IGNORECASE)
_DIR_DEC_RE = re.compile(r"\b(?:decreas|declin|drop|fell|fall|lower|reduc)\w*\b", re.IGNORECASE)


class NumericalVerifier:
    """Verifies exact Decimal values, percentage vs percentage points, currencies, directions & derived calculations."""

    @staticmethod
    def verify(*, claim_id: str, claim_text: str, evidence_texts: List[str]) -> NumericalVerificationDetail:
        claim_quants = extract_quantities(claim_text)
        if not claim_quants:
            return NumericalVerificationDetail(claim_id=claim_id, passed=True, reason="No numerical quantities in claim.")

        if not evidence_texts:
            return NumericalVerificationDetail(
                claim_id=claim_id,
                passed=False,
                reason="No supporting evidence available to verify numerical quantities.",
                extracted_values=[q.raw for q in claim_quants],
            )

        joined_ev = " ".join(evidence_texts)
        ev_quants: List[ParsedQuantity] = extract_quantities(joined_ev)

        # Direction-of-change check (increase vs decrease)
        c_inc, c_dec = bool(_DIR_INC_RE.search(claim_text)), bool(_DIR_DEC_RE.search(claim_text))
        e_inc, e_dec = bool(_DIR_INC_RE.search(joined_ev)), bool(_DIR_DEC_RE.search(joined_ev))
        if (c_inc and e_dec and not e_inc) or (c_dec and e_inc and not e_dec):
            return NumericalVerificationDetail(
                claim_id=claim_id,
                passed=False,
                reason="Direction of numerical change (increase vs decrease) disagrees with evidence.",
                extracted_values=[q.raw for q in claim_quants],
            )

        # Percentage vs Percentage-Points confusion guard
        if _PCT_POINT_RE.search(claim_text) and not _PCT_POINT_RE.search(joined_ev) and any(eq.is_percentage for eq in ev_quants):
            return NumericalVerificationDetail(
                claim_id=claim_id,
                passed=False,
                reason="Claim states 'percentage points' whereas evidence specifies relative percentage.",
                extracted_values=[q.raw for q in claim_quants],
            )

        unmatched: List[ParsedQuantity] = []
        for cq in claim_quants:
            matched = False
            for eq in ev_quants:
                # Never auto-convert between distinct currencies without authorized FX rate
                if cq.currency and eq.currency and cq.currency != eq.currency:
                    continue
                if cq.currency and not eq.currency:
                    continue
                if cq.is_percentage != eq.is_percentage:
                    continue
                diff = abs(cq.value - eq.value)
                tol = max(Decimal("0.0001"), abs(eq.value) * Decimal("0.005"))  # <= 0.5% rounding tolerance
                if diff <= tol:
                    matched = True
                    break
            if not matched:
                unmatched.append(cq)

        if not unmatched:
            return NumericalVerificationDetail(
                claim_id=claim_id,
                passed=True,
                reason="All Decimal quantities, currencies, and units verified.",
                extracted_values=[q.raw for q in claim_quants],
            )

        # Check derived multiplication / division / addition / subtraction across evidence quantities (1 pair)
        if len(unmatched) == 1 and len(ev_quants) >= 2:
            target = unmatched[0]
            for i in range(len(ev_quants)):
                for j in range(i + 1, len(ev_quants)):
                    a, b = ev_quants[i].value, ev_quants[j].value
                    ops = [("multiply", a * b), ("add", a + b), ("subtract", abs(a - b))]
                    if b != 0:
                        ops.append(("divide", a / b))
                    for op_name, res in ops:
                        if abs(res - target.value) <= max(Decimal("0.01"), abs(target.value) * Decimal("0.005")):
                            return NumericalVerificationDetail(
                                claim_id=claim_id,
                                passed=True,
                                reason=f"Derived value verified via {op_name}({a}, {b}) = {target.value}.",
                                extracted_values=[q.raw for q in claim_quants],
                                derived_operation=op_name,
                                derived_inputs=[float(a), float(b)],
                                derived_result=float(target.value),
                            )

        # Check derived enumeration count (e.g. "5 technologies: React.js, Node.js, Express.js, MySQL, and LLM APIs")
        if len(unmatched) == 1:
            cnt_val = is_verified_enumeration_count(claim_text, joined_ev, unmatched[0])
            if cnt_val is not None:
                return NumericalVerificationDetail(
                    claim_id=claim_id,
                    passed=True,
                    reason=f"Derived item count verified ({cnt_val} grounded items found in evidence).",
                    extracted_values=[q.raw for q in claim_quants],
                    derived_operation="count_items",
                    derived_result=float(cnt_val),
                )

        return NumericalVerificationDetail(
            claim_id=claim_id,
            passed=False,
            reason=f"Unverified or mismatched numerical value(s): {[u.raw for u in unmatched]}.",
            extracted_values=[q.raw for q in claim_quants],
        )
