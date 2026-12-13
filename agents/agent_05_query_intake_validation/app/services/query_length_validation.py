"""Stage 5: Empty Query, Character Limit & Tokenizer-Aware Length Validation."""
import re
from typing import Optional

from agents.agent_05_query_intake_validation.app.core.config import settings
from agents.agent_05_query_intake_validation.app.core.exceptions import QueryLengthError

_TOKENIZER_CACHE: dict[str, object] = {}


def _load_tokenizer(model_name: str):
    if model_name in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[model_name]
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        _TOKENIZER_CACHE[model_name] = tok
        return tok
    except Exception:
        _TOKENIZER_CACHE[model_name] = None
        return None


class QueryLengthValidationService:
    """Validates non-empty queries, character bounds, and downstream tokenizer token bounds.
    Never truncates user queries; rejects oversized queries deterministically.
    """

    def __init__(
        self,
        min_chars: int | None = None,
        max_chars: int | None = None,
        max_tokens: Optional[int] = None,
        tokenizer_model: str | None = None,
    ):
        self.min_chars = settings.MIN_QUERY_CHARS if min_chars is None else min_chars
        self.max_chars = settings.MAX_QUERY_CHARS if max_chars is None else max_chars
        self.max_tokens = settings.MAX_QUERY_TOKENS if max_tokens is None else max_tokens
        self.tokenizer_model = tokenizer_model or settings.EMBEDDING_TOKENIZER_MODEL

    def count_tokens(self, text: str) -> int:
        """Counts tokens using downstream embedding tokenizer with deterministic subword fallback."""
        if not text:
            return 0
        tok = _load_tokenizer(self.tokenizer_model)
        if tok is not None:
            try:
                return len(tok.encode(text, add_special_tokens=False))
            except Exception:
                pass

        # Deterministic subword estimation fallback (Unicode words + punctuation)
        parts = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        estimated = 0
        for part in parts:
            estimated += (len(part) // 4 + 1) if len(part) > 6 else 1
        return max(1, estimated)

    def validate(self, normalized_query: str) -> tuple[int, int]:
        """Validates emptiness, char length, and token count.

        Returns:
            (char_length, token_count)
        """
        if not normalized_query or not normalized_query.strip():
            raise QueryLengthError(
                code="EMPTY_QUERY",
                message="Query message cannot be empty or whitespace-only.",
            )

        char_len = len(normalized_query)
        if char_len < self.min_chars:
            raise QueryLengthError(
                code="QUERY_TOO_SHORT",
                message=f"Query must be at least {self.min_chars} characters long.",
                details={"min_query_chars": self.min_chars, "actual_chars": char_len},
            )

        if char_len > self.max_chars:
            raise QueryLengthError(
                code="QUERY_TOO_LONG",
                message="The query exceeds the configured maximum length.",
                details={"max_query_chars": self.max_chars, "actual_chars": char_len},
            )

        token_count = self.count_tokens(normalized_query)
        if self.max_tokens is not None and token_count > self.max_tokens:
            raise QueryLengthError(
                code="QUERY_TOKEN_LIMIT_EXCEEDED",
                message="The query exceeds the configured maximum token limit.",
                details={"max_query_tokens": self.max_tokens, "actual_tokens": token_count},
            )

        return char_len, token_count
