"""Section 10 & 20: End-to-End Grounding, Numerical, Temporal, Consistency & Safety Validator."""
from typing import Dict, List, Tuple

from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.grounding.claim_extractor import ClaimExtractor
from agents.agent_14_grounded_answer_generation.app.grounding.contradiction_checker import ContradictionChecker
from agents.agent_14_grounded_answer_generation.app.grounding.entailment_checker import EntailmentChecker
from agents.agent_14_grounded_answer_generation.app.grounding.evidence_matcher import EvidenceMatcher
from agents.agent_14_grounded_answer_generation.app.grounding.numerical_validator import NumericalValidator
from agents.agent_14_grounded_answer_generation.app.models.claim_models import (
    ClaimGroundingStatus,
    GeneratedClaim,
    ValidationSummary,
)
from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
)
from agents.agent_14_grounded_answer_generation.app.safety.output_safety_validator import OutputSafetyValidator


class GroundingValidator:
    """Runs independent post-generation verification across claims, numbers, dates, conflicts, citations & safety."""

    @staticmethod
    def verify(
        *,
        request: Agent14GenerateRequest,
        answer_text: str,
        raw_claims: List[Dict] | None,
        evidence_list: List[ContextEvidenceItemInput],
    ) -> Tuple[List[GeneratedClaim], ValidationSummary]:
        ev_by_id: Dict[str, ContextEvidenceItemInput] = {e.chunk_id: e for e in evidence_list}
        extracted = ClaimExtractor.extract(answer_text=answer_text, raw_claims=raw_claims)

        verified_claims: List[GeneratedClaim] = []
        unsupported_msgs: List[str] = []
        num_mismatches: List[str] = []
        temporal_issues: List[str] = []
        all_cited_ids: List[str] = []

        sup_count = 0
        cited_sup_count = 0
        entail_sum = 0.0

        for cl in extracted:
            all_cited_ids.extend(cl.citations)
            matched_ev = EvidenceMatcher.match_claim(
                claim_text=cl.text,
                cited_chunk_ids=cl.citations,
                evidence_by_id=ev_by_id,
            )

            # Invalid citation reference check
            invalid_cits = [c for c in cl.citations if c not in ev_by_id]
            if invalid_cits:
                unsupported_msgs.append(f"Claim '{cl.claim_id}' cites unknown chunk IDs: {invalid_cits}")
                verified_claims.append(
                    cl.model_copy(
                        update={
                            "grounding_status": ClaimGroundingStatus.UNSUPPORTED,
                            "entailment_score": 0.0,
                            "notes": f"Invalid citations: {invalid_cits}",
                        }
                    )
                )
                continue

            if not matched_ev:
                unsupported_msgs.append(f"Claim '{cl.claim_id}' has no supporting evidence.")
                verified_claims.append(
                    cl.model_copy(
                        update={
                            "grounding_status": ClaimGroundingStatus.UNSUPPORTED,
                            "entailment_score": 0.0,
                            "notes": "No matching approved evidence chunk.",
                        }
                    )
                )
                continue

            # Numerical & Date check
            num_ok, num_reason = NumericalValidator.validate_claim(
                claim_text=cl.text,
                evidence_texts=[e.text for e in matched_ev],
            )
            if not num_ok:
                num_mismatches.append(f"{cl.claim_id}: {num_reason}")
                verified_claims.append(
                    cl.model_copy(
                        update={
                            "grounding_status": ClaimGroundingStatus.NUMERICAL_MISMATCH,
                            "entailment_score": 0.0,
                            "matched_evidence_ids": [e.chunk_id for e in matched_ev],
                            "notes": num_reason,
                        }
                    )
                )
                continue

            # Temporal check (superseded / expired check)
            if any(e.superseded for e in matched_ev):
                temporal_issues.append(f"{cl.claim_id}: relies on superseded evidence chunk.")

            # Entailment & negation check
            entailed, e_score, pol_conflict, e_reason = EntailmentChecker.check(
                claim_text=cl.text,
                evidence_items=matched_ev,
                min_threshold=settings.MIN_ENTAILMENT_THRESHOLD,
            )
            entail_sum += e_score

            if pol_conflict:
                status = ClaimGroundingStatus.CONTRADICTED
                unsupported_msgs.append(f"{cl.claim_id}: {e_reason}")
            elif entailed:
                status = ClaimGroundingStatus.SUPPORTED
                sup_count += 1
                valid_cits = [c for c in cl.citations if c in ev_by_id]
                if not valid_cits and matched_ev:
                    # Attach verified matched chunk ID cleanly if prose lacked explicit [bracket] ref? No — check citation coverage honestly!
                    cited_sup_count += 0
                else:
                    cited_sup_count += 1
            else:
                status = ClaimGroundingStatus.UNSUPPORTED
                unsupported_msgs.append(f"{cl.claim_id}: {e_reason}")

            verified_claims.append(
                cl.model_copy(
                    update={
                        "grounding_status": status,
                        "entailment_score": e_score,
                        "matched_evidence_ids": [e.chunk_id for e in matched_ev],
                        "notes": e_reason,
                    }
                )
            )

        cons_ok, cons_issues = ContradictionChecker.check_consistency(
            claims=verified_claims,
            answer_text=answer_text,
            source_conflicts=request.conflicts,
        )

        safe_ok, safe_issues = OutputSafetyValidator.validate(
            answer_text=answer_text,
            cited_chunk_ids=all_cited_ids,
            allowed_chunk_ids=set(ev_by_id.keys()),
        )

        total_claims = len(verified_claims)
        g_score = round(sup_count / max(1, total_claims), 4) if total_claims else 0.0
        cit_cov = round(cited_sup_count / max(1, sup_count), 4) if sup_count else 0.0

        # Separate metrics per Section 14
        ev_cov = round(len({e.chunk_id for c in verified_claims for e in evidence_list if e.chunk_id in c.matched_evidence_ids}) / max(1, len(evidence_list)), 4)
        ret_conf = round(sum(float(e.metadata.get("priority_score", 0.75)) for e in evidence_list) / max(1, len(evidence_list)), 4) if evidence_list else 0.0

        g_passed = bool(total_claims > 0 and sup_count == total_claims and not num_mismatches)
        c_passed = bool(sup_count > 0 and cit_cov >= settings.TARGET_CITATION_COVERAGE and not [c for c in all_cited_ids if c not in ev_by_id])

        summary = ValidationSummary(
            grounding_passed=g_passed,
            citations_passed=c_passed,
            numerical_passed=len(num_mismatches) == 0,
            temporal_passed=len(temporal_issues) == 0,
            consistency_passed=cons_ok,
            safety_passed=safe_ok,
            retrieval_confidence=ret_conf,
            evidence_coverage_score=ev_cov,
            grounding_score=g_score,
            citation_coverage_ratio=cit_cov,
            unsupported_claims=unsupported_msgs,
            numerical_mismatches=num_mismatches,
            temporal_issues=temporal_issues,
            consistency_issues=cons_issues,
            safety_violations=safe_issues,
        )
        return verified_claims, summary
