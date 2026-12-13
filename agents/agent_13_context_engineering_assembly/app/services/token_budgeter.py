"""Section 13: Model-Aware Tokenizer Adapter & Dynamic Token Budget Manager."""
import math
import re
from typing import Dict, List, Optional, Tuple

from agents.agent_13_context_engineering_assembly.app.config.model_windows import resolve_model_spec
from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    TokenBudgetBreakdown,
    WorkingEvidence,
)

# Matches subword chunks: words, multi-digit clusters, punctuation, CJK/Unicode symbols
_BPE_PIECE_RE = re.compile(r"\s+|[A-Za-z]{1,6}|[0-9]{1,3}|[^\sA-Za-z0-9]")


_TOKENIZER_CACHE: Dict[str, object] = {}


class TokenizerAdapter:
    """Provider-independent tokenizer adapter preferring locally cached HF tokenizers with deterministic BPE subword estimation."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._hf_tokenizer = None
        self.backend_name = "deterministic_subword_bpe"
        self._try_load_local_tokenizer()

    def _try_load_local_tokenizer(self) -> None:
        name_map = {
            "gemini-1.5-flash": "BAAI/bge-small-en-v1.5",
            "gemini-1.5-pro": "BAAI/bge-small-en-v1.5",
        }
        candidate = name_map.get(self.model_name.lower())
        if not candidate:
            return
        if candidate in _TOKENIZER_CACHE:
            cached = _TOKENIZER_CACHE[candidate]
            if cached is not None:
                self._hf_tokenizer = cached
                self.backend_name = f"transformers:{candidate}"
            return
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(candidate, local_files_only=True)
            _TOKENIZER_CACHE[candidate] = tok
            self._hf_tokenizer = tok
            self.backend_name = f"transformers:{candidate}"
        except Exception:
            _TOKENIZER_CACHE[candidate] = None
            self._hf_tokenizer = None

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._hf_tokenizer is not None:
            try:
                return len(self._hf_tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass
        pieces = _BPE_PIECE_RE.findall(text)
        # Non-whitespace subword tokens + slight overhead for long multi-byte Unicode scripts
        non_ws = [p for p in pieces if not p.isspace()]
        ws_groups = sum(1 for p in pieces if p.isspace())
        return max(1, len(non_ws) + math.ceil(ws_groups * 0.15))


class TokenBudgetManager:
    """Computes model context windows dynamically & validates priority/exception/conflict token fit."""

    def __init__(self, model_name: str, *, context_window_override: Optional[int] = None, output_reserve_override: Optional[int] = None) -> None:
        self.spec = resolve_model_spec(model_name, context_window_override)
        self.output_reserve = output_reserve_override if output_reserve_override is not None else self.spec.default_output_reserve
        self.tokenizer = TokenizerAdapter(self.spec.model_name)

    def calculate_budget(
        self,
        *,
        system_prompt: str,
        original_query: str,
        conversation_history: List[Dict[str, str]],
        instruction_text: str,
        tool_context_text: str,
        evidence: List[WorkingEvidence],
    ) -> Tuple[TokenBudgetBreakdown, List[WorkingEvidence]]:
        sys_t = self.tokenizer.count_tokens(system_prompt)
        q_t = self.tokenizer.count_tokens(original_query)
        hist_text = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in (conversation_history or []))
        hist_t = self.tokenizer.count_tokens(hist_text)
        inst_t = self.tokenizer.count_tokens(instruction_text)
        tool_t = self.tokenizer.count_tokens(tool_context_text)

        overhead = sys_t + q_t + hist_t + inst_t + tool_t + self.output_reserve + self.spec.safety_margin
        available = max(0, self.spec.context_window - overhead)

        tokenized_evidence: List[WorkingEvidence] = []
        total_cand_tokens = 0
        for item in evidence:
            tc = self.tokenizer.count_tokens(item.assembled_text)
            total_cand_tokens += tc
            tokenized_evidence.append(item.model_copy(update={"token_count": tc}))

        breakdown = TokenBudgetBreakdown(
            generation_model=self.spec.model_name,
            tokenizer_backend=self.tokenizer.backend_name,
            model_context_window=self.spec.context_window,
            system_tokens=sys_t,
            query_tokens=q_t,
            history_tokens=hist_t,
            instruction_tokens=inst_t,
            tool_tokens=tool_t,
            output_reserve=self.output_reserve,
            safety_margin=self.spec.safety_margin,
            available_evidence_tokens=available,
            total_candidate_tokens=total_cand_tokens,
            allocated_evidence_tokens=min(total_cand_tokens, available),
            overflow_detected=total_cand_tokens > available,
        )
        return breakdown, tokenized_evidence

    @staticmethod
    def select_within_budget(
        *,
        evidence: List[WorkingEvidence],
        available_tokens: int,
    ) -> Tuple[List[WorkingEvidence], int, bool]:
        """Priority, exception & conflict-preserving budget allocation (never silently truncates chunks)."""
        if available_tokens <= 0 and evidence:
            return [], 0, True

        # Protected items (exceptions, conflicts, primary rules) get first allocation
        ordered = sorted(
            evidence,
            key=lambda x: (0 if (x.is_protected or x.has_exception or x.has_conflict) else 1, -x.priority_score, x.chunk_id),
        )
        allocated: List[WorkingEvidence] = []
        used = 0
        protected_overflow = False

        for item in ordered:
            if used + item.token_count <= available_tokens:
                allocated.append(item)
                used += item.token_count
            elif item.is_protected or item.has_exception or item.has_conflict:
                protected_overflow = True

        # Restore logical priority score descending order after allocation
        allocated.sort(key=lambda x: (-x.priority_score, x.chunk_id))
        return allocated, used, (protected_overflow or (not allocated and bool(evidence)))
