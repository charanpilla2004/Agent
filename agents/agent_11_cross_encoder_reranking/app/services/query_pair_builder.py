"""Query-Document Pair Builder & Real Subword Token Length Manager for Agent 11."""
from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional, Tuple

from agents.agent_11_cross_encoder_reranking.app.config.settings import settings
from agents.agent_11_cross_encoder_reranking.app.services.candidate_preprocessor import PreparedCandidate

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class QueryDocumentPair:
    chunk_id: str
    document_id: str
    tenant_id: str
    query: str
    document_text: str
    query_tokens: int
    doc_tokens: int
    truncated: bool


class TokenLengthManager:
    """Enforces model max_seq_length using real Transformers subword tokenization (never raw chars alone)."""

    def __init__(self, tokenizer: Optional[Any] = None, max_seq_length: int = 512):
        self.tokenizer = tokenizer or self._load_default_tokenizer()
        self.max_seq_length = max(32, int(max_seq_length))

    @staticmethod
    def _load_default_tokenizer() -> Optional[Any]:
        try:
            from transformers import AutoTokenizer
            return AutoTokenizer.from_pretrained(
                settings.FALLBACK_TOKENIZER_NAME,
                local_files_only=True,
            )
        except Exception:
            return None

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self.tokenizer is not None:
            try:
                return len(self.tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass
        # Subword-aware structural estimation fallback ONLY if no tokenizer artifact exists
        return len(re.findall(r"\w+|[^\w\s]", text))

    def decode_truncate(self, text: str, max_tokens: int) -> Tuple[str, int, bool]:
        if max_tokens <= 0 or not text:
            return "", 0, bool(text)
        total = self.count_tokens(text)
        if total <= max_tokens:
            return text, total, False

        # Preserve heading / first sentence structure using sentence-aware budget accumulation
        segments = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text) if seg.strip()]
        kept: List[str] = []
        used = 0
        for seg in segments:
            seg_toks = self.count_tokens(seg)
            if used + seg_toks <= max_tokens:
                kept.append(seg)
                used += seg_toks
            elif not kept and self.tokenizer is not None:
                # Truncate very long single table/code/clause block cleanly at token boundary
                try:
                    ids = self.tokenizer.encode(seg, add_special_tokens=False, truncation=True, max_length=max_tokens)
                    decoded = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
                    return decoded, len(ids), True
                except Exception:
                    words = seg.split()
                    est = words[: max(1, int(max_tokens * 0.75))]
                    out = " ".join(est)
                    return out, self.count_tokens(out), True
            else:
                break

        result = "\n".join(kept) if kept else text[: max(32, max_tokens * 3)]
        return result, self.count_tokens(result), True

    def enforce_pair_budget(
        self,
        *,
        query: str,
        doc_text: str,
        special_tokens_reserve: int = 4,
    ) -> Tuple[str, str, int, int, bool]:
        max_combined = max(16, self.max_seq_length - special_tokens_reserve)
        max_q_budget = max(8, min(self.count_tokens(query), int(max_combined * 0.35)))
        q_out, q_toks, q_trunc = self.decode_truncate(query, max_q_budget)
        doc_budget = max(8, max_combined - q_toks)
        d_out, d_toks, d_trunc = self.decode_truncate(doc_text, doc_budget)
        return q_out, d_out, q_toks, d_toks, (q_trunc or d_trunc)


class QueryPairBuilder:
    """Constructs (original_query, prepared_candidate_text) pairs with optional subquery routing."""

    @staticmethod
    def build_pairs(
        *,
        original_query: str,
        prepared_candidates: List[PreparedCandidate],
        token_manager: TokenLengthManager,
        subqueries: Optional[Dict[str, str]] = None,
        prefer_subquery: bool = False,
    ) -> List[QueryDocumentPair]:
        pairs: List[QueryDocumentPair] = []
        sq_map = subqueries or {}

        for pc in prepared_candidates:
            eff_query = original_query.strip()
            if prefer_subquery and pc.subquestion_ids and sq_map:
                first_sq = sq_map.get(pc.subquestion_ids[0])
                if first_sq and first_sq.strip():
                    eff_query = first_sq.strip()

            q_out, d_out, q_toks, d_toks, was_trunc = token_manager.enforce_pair_budget(
                query=eff_query,
                doc_text=pc.enriched_text or pc.prepared_text,
            )
            pairs.append(
                QueryDocumentPair(
                    chunk_id=pc.candidate.chunk_id,
                    document_id=pc.candidate.document_id,
                    tenant_id=pc.candidate.tenant_id,
                    query=q_out,
                    document_text=d_out,
                    query_tokens=q_toks,
                    doc_tokens=d_toks,
                    truncated=was_trunc,
                )
            )
        return pairs
