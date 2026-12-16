"""Task 1: Atomic Claim Extraction Using Cached spaCy Pipeline & Compound/Qualifier Decomposition."""
import re
from typing import Any, Dict, List, Optional

from agents.agent_15_claim_verification.app.api.schemas.claim import ExtractedClaim
from agents.agent_15_claim_verification.app.core.claim_classifier import ClaimClassifier

_NLP_INSTANCE: Optional[Any] = None
_NLP_TRIED = False

_CIT_INLINE_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")
_COND_RE = re.compile(
    r"\b(?:only if|unless|except(?:\s+(?:when|for|during|in\s+case\s+of))?|provided that|subject to|"
    r"after\s+[^,.;]+|during\s+[^,.;]+|if\s+[^,.;]+|for\s+(?:permanent|contract|full[- ]time|part[- ]time|executive)\s+\w+)\b",
    re.IGNORECASE,
)
_QUAL_RE = re.compile(r"\b(?:approximately|about|up to|at least|no more than|maximum|minimum|typically|generally|may|might)\b", re.IGNORECASE)
_NEG_RE = re.compile(r"\b(?:not|never|no|none|neither|cannot|can't|won't|prohibited|forbidden|ineligible|excluded|exempt|does not apply)\b", re.IGNORECASE)
_COMPOUND_SPLIT_RE = re.compile(r"\s+(?:and|while|whereas|but)\s+(?=(?:[A-Za-z]{2,}\s+(?:can|may|must|shall|will|receive|are|is|have|has|get|require|specify|specifies|provides?)|employees?|staff|it|they|another)\b)", re.IGNORECASE)


def _get_spacy_nlp() -> Optional[Any]:
    global _NLP_INSTANCE, _NLP_TRIED
    if _NLP_TRIED:
        return _NLP_INSTANCE
    _NLP_TRIED = True
    try:
        import spacy
        try:
            _NLP_INSTANCE = spacy.load("en_core_web_sm")
        except Exception:
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
            _NLP_INSTANCE = nlp
    except Exception:
        _NLP_INSTANCE = None
    return _NLP_INSTANCE


class ClaimExtractor:
    """Splits generated answers into atomic verifiable claims retaining parent context, conditions & citations."""

    @staticmethod
    def _segment_sentences(text: str) -> List[str]:
        raw = (text or "").strip()
        if not raw:
            return []
        nlp = _get_spacy_nlp()
        raw_sents: List[str] = []
        # Split on line breaks first so headings and bullet lists never collapse into a single spaCy sentence
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if nlp is not None:
            try:
                for ln in lines:
                    doc = nlp(ln)
                    raw_sents.extend(s.text.strip() for s in doc.sents if s.text.strip())
            except Exception:
                raw_sents = []
        if not raw_sents:
            raw_sents = [s.strip() for ln in lines for s in re.split(r"(?<=[.!?])\s+", ln) if s.strip()]

        # Re-attach trailing standalone citation-tag fragments ("[CIT-1]", "[CIT-1] [CIT-2]") to the preceding sentence
        merged: List[str] = []
        only_tags_re = re.compile(r"^(?:\[[A-Za-z0-9_.:-]+\][\s,;.]*)+$")
        for s in raw_sents:
            if merged and only_tags_re.match(s):
                merged[-1] = f"{merged[-1]} {s}".strip()
            else:
                merged.append(s)
        return [s for s in merged if len(s) >= 6]

    @staticmethod
    def _split_compound(sentence: str) -> List[str]:
        parts = [p.strip(" .;") for p in _COMPOUND_SPLIT_RE.split(sentence) if len(p.strip()) >= 10]
        if len(parts) <= 1:
            return [sentence]
        # Inherit leading subject phrase when second clause begins directly with auxiliary/modal verb
        subj_prefix = sentence.split()[0] if sentence.split() else "Policy"
        out: List[str] = []
        for idx, p in enumerate(parts):
            c_txt = p
            if idx > 0 and re.match(r"^(?:can|may|must|shall|will|receive|receives|require|requires|is|are)\b", p, re.IGNORECASE):
                c_txt = f"{subj_prefix} {p}"
            if not c_txt.endswith((".", "!", "?")):
                c_txt += "."
            out.append(c_txt)
        return out

    @staticmethod
    def extract(
        *,
        generated_answer: str,
        structured_claims: Optional[List[Dict[str, Any]]] = None,
    ) -> List[ExtractedClaim]:
        claims: List[ExtractedClaim] = []
        seen_norms: set[str] = set()
        pos = 0

        # If Agent 14 provided structured claims, verify ALL of them cleanly first while cross-checking prose!
        for rc in structured_claims or []:
            if not isinstance(rc, dict):
                continue
            txt = str(rc.get("text") or rc.get("claim_text") or "").strip()
            if not txt:
                continue
            cits = [str(c).strip() for c in (rc.get("citations") or []) if str(c).strip()]
            for m in _CIT_INLINE_RE.findall(txt):
                if m not in cits:
                    cits.append(m)
            clean_key = re.sub(r"\s+", " ", _CIT_INLINE_RE.sub("", txt).strip().lower())
            seen_norms.add(clean_key)
            claims.append(
                ExtractedClaim(
                    claim_id=str(rc.get("claim_id") or f"CLM-{len(claims) + 1:03d}"),
                    original_sentence=str(rc.get("original_sentence") or txt),
                    claim_text=txt,
                    claim_type=ClaimClassifier.classify(txt),
                    conditions=[m.group(0).strip() for m in _COND_RE.finditer(txt)],
                    qualifiers=[m.group(0).strip() for m in _QUAL_RE.finditer(txt)],
                    negations=[m.group(0).strip() for m in _NEG_RE.finditer(txt)],
                    attached_citations=cits,
                    answer_position=pos,
                )
            )
            pos += 1

        sentences = ClaimExtractor._segment_sentences(generated_answer)
        for sent in sentences:
            # Skip non-factual abstention, limitation headers, missing-scope disclosures & standalone Markdown headings
            stripped_sent = sent.strip()
            if re.match(
                r"^(?:note:|limitations?:|insufficient\b|no verified\b|"
                r"the uploaded documents do not contain\b|could not be found in the uploaded documents\b|"
                r"your question could refer to multiple\b|could you clarify which\b|which one would you like\b|"
                r"#{1,4}\s+[A-Za-z0-9 &/-]{2,55}$|\*\*[A-Za-z0-9 &/-]{2,55}\*\*$)",
                stripped_sent,
                re.IGNORECASE,
            ):
                continue
            sent_cits = list(dict.fromkeys(_CIT_INLINE_RE.findall(sent)))
            sent_clean = _CIT_INLINE_RE.sub("", sent).strip()
            sent_clean = re.sub(r"^(?:[-•*]|\d+[.)])\s+", "", sent_clean).strip().strip("*").strip()
            if len(sent_clean) < 10 or sent_clean.endswith(":"):
                continue
            sent_key = re.sub(r"\s+", " ", sent_clean.lower())
            if sent_key in seen_norms:
                continue
            if any(sent_key in sk or sk in sent_key for sk in seen_norms if len(sk) >= 8):
                continue

            sub_parts = ClaimExtractor._split_compound(sent_clean)
            for sp in sub_parts:
                sp_key = re.sub(r"\s+", " ", sp.strip().lower())
                if not sp_key or sp_key in seen_norms:
                    continue
                seen_norms.add(sp_key)
                claims.append(
                    ExtractedClaim(
                        claim_id=f"CLM-{len(claims) + 1:03d}",
                        original_sentence=sent,
                        claim_text=sp,
                        claim_type=ClaimClassifier.classify(sp),
                        conditions=[m.group(0).strip() for m in _COND_RE.finditer(sent)],
                        qualifiers=[m.group(0).strip() for m in _QUAL_RE.finditer(sp)],
                        negations=[m.group(0).strip() for m in _NEG_RE.finditer(sp)],
                        attached_citations=list(sent_cits),
                        answer_position=pos,
                    )
                )
                pos += 1

        return claims
