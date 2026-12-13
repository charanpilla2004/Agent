"""Section 14: Extractive Context Compressor with Table/Dependency Safety & Fidelity Validator."""
import re
from typing import List, Set, Tuple

from agents.agent_13_context_engineering_assembly.app.config.settings import settings
from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import WorkingEvidence
from agents.agent_13_context_engineering_assembly.app.services.token_budgeter import TokenizerAdapter

_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_NEG_RE = re.compile(r"\b(?:not|never|no|except|unless|without|prohibited|forbidden|exempt|does not apply)\b", re.IGNORECASE)
_EXC_COND_RE = re.compile(r"\b(?:except|unless|however|notwithstanding|subject to|provided that|only if|exempt|means|defined as)\b", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|\b(?:19|20)\d{2})\b")


def _terms(text: str) -> Set[str]:
    return {w.lower() for w in re.findall(r"[a-z0-9]{2,}", text or "")}


def _segment_sentences(text: str) -> List[str]:
    # Preserve markdown tables & line-delimited header/row blocks carefully
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    out: List[str] = []
    for ln in lines:
        if "|" in ln and ln.count("|") >= 2:
            out.append(ln)
        else:
            parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", ln) if p.strip()]
            out.extend(parts)
    return out


class CompressionValidator:
    """Verifies numeric, date, negation, condition, and exception preservation; triggers fallback on violation."""

    @staticmethod
    def validate(*, original_text: str, compressed_text: str) -> Tuple[bool, str]:
        if not compressed_text or not compressed_text.strip():
            return False, "empty_compressed_output"

        orig_nums = set(_NUM_RE.findall(original_text))
        comp_nums = set(_NUM_RE.findall(compressed_text))
        if orig_nums and not (orig_nums & comp_nums):
            return False, "missing_numeric_facts"

        orig_dates = set(_DATE_RE.findall(original_text))
        comp_dates = set(_DATE_RE.findall(compressed_text))
        if orig_dates and not orig_dates.issubset(comp_dates):
            return False, "missing_date_constraints"

        orig_negs = {w.lower() for w in _NEG_RE.findall(original_text)}
        comp_negs = {w.lower() for w in _NEG_RE.findall(compressed_text)}
        if orig_negs and not orig_negs.issubset(comp_negs):
            return False, "negation_or_exclusion_dropped"

        orig_excs = {w.lower() for w in _EXC_COND_RE.findall(original_text)}
        comp_excs = {w.lower() for w in _EXC_COND_RE.findall(compressed_text)}
        if orig_excs and not orig_excs.issubset(comp_excs):
            return False, "exception_or_condition_dropped"

        return True, "ok"


class ExtractiveContextCompressor:
    """Query-focused extractive & table-aware compressor with automatic fidelity fallback."""

    @staticmethod
    def compress(
        *,
        original_query: str,
        evidence: List[WorkingEvidence],
        target_tokens: int,
        tokenizer: TokenizerAdapter,
        allow_abstractive: bool = False,
    ) -> Tuple[List[WorkingEvidence], int, int, List[str]]:
        if not evidence:
            return evidence, 0, 0, []

        q_terms = _terms(original_query)
        compressed_items: List[WorkingEvidence] = []
        compressed_count = 0
        fallback_count = 0
        warnings: List[str] = []

        # Distribute proportional per-chunk token target when overall budget is tight
        total_now = sum(e.token_count or tokenizer.count_tokens(e.assembled_text) for e in evidence)
        if total_now <= target_tokens:
            return evidence, 0, 0, []

        keep_ratio = max(0.35, min(0.85, target_tokens / max(1, total_now)))

        for item in evidence:
            raw = item.assembled_text or ""
            orig_toks = item.token_count or tokenizer.count_tokens(raw)

            # Never alter protected conflict/exception blocks below safe floor
            sents = _segment_sentences(raw)
            if len(sents) <= settings.COMPRESSION_MIN_SENTENCE_RETENTION:
                compressed_items.append(item.model_copy(update={"token_count": orig_toks}))
                continue

            # Score each sentence: query overlap + exception/condition/table/numeric safety
            scored_sents: List[Tuple[int, float, str, bool]] = []
            for s_idx, sent in enumerate(sents):
                st = _terms(sent)
                q_ov = len(q_terms & st) / max(1, len(q_terms)) if q_terms else 0.0
                has_cond = bool(_EXC_COND_RE.search(sent) or _NEG_RE.search(sent) or _DATE_RE.search(sent))
                is_table_header = "|" in sent and (s_idx <= 1 or "---" in sent or "header" in sent.lower())
                must_keep = has_cond or is_table_header or (s_idx == 0)
                score = q_ov + (0.6 if has_cond else 0.0) + (0.2 if _NUM_RE.search(sent) else 0.0)
                scored_sents.append((s_idx, score, sent, must_keep))

            target_sents = max(settings.COMPRESSION_MIN_SENTENCE_RETENTION, int(round(len(sents) * keep_ratio)))
            chosen_indices: Set[int] = {idx for idx, _, _, mk in scored_sents if mk}

            # Fill remaining slots cleanly avoiding exact sentence duplication
            seen_norm: Set[str] = {re.sub(r"\s+", " ", scored_sents[idx][2].lower()) for idx in chosen_indices}
            for s_idx, sc, sent, _ in sorted(scored_sents, key=lambda t: (-t[1], t[0])):
                if len(chosen_indices) >= target_sents:
                    break
                sn = re.sub(r"\s+", " ", sent.lower())
                if s_idx not in chosen_indices and sn not in seen_norm:
                    chosen_indices.add(s_idx)
                    seen_norm.add(sn)

            ordered_idx = sorted(chosen_indices)
            candidate_text = "\n".join(scored_sents[i][2] for i in ordered_idx)
            sent_ids = [f"{item.chunk_id}-S{i + 1}" for i in ordered_idx]

            valid, reason = CompressionValidator.validate(original_text=raw, compressed_text=candidate_text)
            if not valid:
                fallback_count += 1
                warnings.append(f"Compression fallback to original for chunk '{item.chunk_id}': {reason}")
                compressed_items.append(item.model_copy(update={"token_count": orig_toks}))
                continue

            new_toks = tokenizer.count_tokens(candidate_text)
            if new_toks >= orig_toks:
                compressed_items.append(item.model_copy(update={"token_count": orig_toks}))
                continue

            compressed_count += 1
            ratio = round(new_toks / max(1, orig_toks), 4)
            updated_cits = [
                c.model_copy(
                    update={
                        "sentence_ids": sent_ids,
                        "compression_method": "extractive_dependency_aware",
                        "compression_ratio": ratio,
                    }
                )
                for c in item.consolidated_citations
            ]
            compressed_items.append(
                item.model_copy(
                    update={
                        "assembled_text": candidate_text,
                        "token_count": new_toks,
                        "compressed": True,
                        "compression_method": "extractive_dependency_aware",
                        "compression_ratio": ratio,
                        "sentence_ids": sent_ids,
                        "consolidated_citations": updated_cits,
                    }
                )
            )

        return compressed_items, compressed_count, fallback_count, warnings
