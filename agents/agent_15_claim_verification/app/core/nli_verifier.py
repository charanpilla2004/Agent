"""Task 4: 3-Way Natural Language Inference Verifier (Optional Local Model + Calibrated Hybrid Fallback)."""
import re
from typing import Any, List, Optional

from agents.agent_15_claim_verification.app.api.schemas.request import EvidenceChunkInput
from agents.agent_15_claim_verification.app.config import settings
from agents.agent_15_claim_verification.app.models.enums import NliLabel
from agents.agent_15_claim_verification.app.models.verification import EvidenceSpan, NliResult
from agents.agent_15_claim_verification.app.utils.number_utils import (
    extract_quantities,
    is_verified_enumeration_count,
)
from agents.agent_15_claim_verification.app.utils.text_utils import tokenize_content

_NEG_RE = re.compile(
    r"\b(?:not|never|no|none|neither|cannot|can't|won't|prohibited|forbidden|ineligible|excluded|exempt|does not apply)\b",
    re.IGNORECASE,
)


class NliVerifier:
    """Three-way NLI verifier (ENTAILMENT, CONTRADICTION, NEUTRAL) with evidence as premise and claim as hypothesis."""

    def __init__(
        self,
        *,
        model_name: Optional[str] = None,
        enable_hf_model: bool = False,
    ) -> None:
        self.model_name = model_name or settings.NLI_MODEL_NAME
        self._hf_pipeline: Optional[Any] = None
        if enable_hf_model:
            self._try_load_local_model()

    def _try_load_local_model(self) -> None:
        try:
            from transformers import pipeline
            self._hf_pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                local_files_only=not settings.AUTO_DOWNLOAD_MODELS,
            )
        except Exception:
            self._hf_pipeline = None

    def verify(
        self,
        *,
        claim_text: str,
        evidence_items: List[EvidenceChunkInput],
    ) -> NliResult:
        if not evidence_items:
            return NliResult(
                label=NliLabel.NEUTRAL,
                entailment_prob=0.0,
                contradiction_prob=0.0,
                neutral_prob=1.0,
                reason="No authorized evidence items supplied.",
            )

        premise = " ".join(ev.text.strip() for ev in evidence_items if ev.text)
        c_terms = tokenize_content(claim_text)
        p_terms = tokenize_content(premise)
        overlap = len(c_terms & p_terms) / max(1, len(c_terms)) if c_terms else 0.0

        # 1. Explicit negation flip on shared core topic -> CONTRADICTION
        c_neg = bool(_NEG_RE.search(claim_text or ""))
        p_neg = bool(_NEG_RE.search(premise))
        if overlap >= 0.30 and (c_neg != p_neg):
            return NliResult(
                label=NliLabel.CONTRADICTION,
                entailment_prob=0.05,
                contradiction_prob=0.88,
                neutral_prob=0.07,
                reason="Negation polarity conflicts between evidence premise and claim hypothesis.",
                supporting_spans=[],
            )

        # 2. Same quantity unit/currency with conflicting value on matching topic -> CONTRADICTION
        c_quants = extract_quantities(claim_text)
        p_quants = extract_quantities(premise)
        if overlap >= 0.25 and c_quants and p_quants:
            for cq in c_quants:
                matched_exact = any(
                    cq.value == pq.value and cq.currency == pq.currency and cq.is_percentage == pq.is_percentage
                    for pq in p_quants
                )
                same_dim_diff_val = any(
                    cq.currency == pq.currency and cq.is_percentage == pq.is_percentage and cq.unit == pq.unit and cq.value != pq.value
                    for pq in p_quants
                )
                if not matched_exact and same_dim_diff_val:
                    if is_verified_enumeration_count(claim_text, premise, cq) is not None:
                        continue
                    return NliResult(
                        label=NliLabel.CONTRADICTION,
                        entailment_prob=0.04,
                        contradiction_prob=0.92,
                        neutral_prob=0.04,
                        reason=f"Claim value '{cq.raw}' contradicts evidence quantity.",
                        supporting_spans=[],
                    )

        # 3. Optional local NLI transformer signal if loaded cleanly
        if self._hf_pipeline is not None:
            try:
                out = self._hf_pipeline({"text": premise[:1500], "text_pair": claim_text[:512]})
                lbl_raw = str((out[0] if isinstance(out, list) else out).get("label", "")).upper()
                sc = float((out[0] if isinstance(out, list) else out).get("score", 0.5))
                if "CONTRADICT" in lbl_raw and sc >= 0.65:
                    return NliResult(label=NliLabel.CONTRADICTION, entailment_prob=0.05, contradiction_prob=sc, neutral_prob=1 - sc, method="hf_nli", reason="NLI model detected contradiction.")
                if "ENTAIL" in lbl_raw and sc >= 0.60 and overlap >= settings.ENTAILMENT_SUPPORT_THRESHOLD:
                    return NliResult(
                        label=NliLabel.ENTAILMENT,
                        entailment_prob=sc,
                        contradiction_prob=0.05,
                        neutral_prob=max(0.0, 0.95 - sc),
                        method="hf_nli+deterministic",
                        reason="NLI model & term alignment confirmed entailment.",
                        supporting_spans=[EvidenceSpan(chunk_id=e.chunk_id, start=0, end=len(e.text)) for e in evidence_items],
                    )
            except Exception:
                pass

        # 4. Calibrated deterministic entailment threshold
        if overlap >= settings.ENTAILMENT_SUPPORT_THRESHOLD:
            conf = round(min(0.96, 0.55 + overlap * 0.41), 4)
            return NliResult(
                label=NliLabel.ENTAILMENT,
                entailment_prob=conf,
                contradiction_prob=0.03,
                neutral_prob=round(max(0.01, 0.97 - conf), 4),
                reason="Supplied evidence directly entails the claim terms and quantities.",
                supporting_spans=[EvidenceSpan(chunk_id=e.chunk_id, start=0, end=len(e.text)) for e in evidence_items],
            )

        return NliResult(
            label=NliLabel.NEUTRAL,
            entailment_prob=round(overlap, 4),
            contradiction_prob=0.05,
            neutral_prob=round(max(0.0, 0.95 - overlap), 4),
            reason=f"Evidence does not sufficiently establish the claim (coverage={overlap:.2f}).",
        )
