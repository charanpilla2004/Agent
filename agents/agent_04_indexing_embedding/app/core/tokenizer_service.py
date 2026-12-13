"""Step 2 & 4: Tokenizer Service & Token Limit Validation.
Counts tokens and validates adherence to embedding model maximum context window (e.g. 512 tokens).
"""
import logging
import re
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class TokenizerService:
    """Manages tokenization and maximum sequence length validation for embeddings."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", max_tokens: int = 512):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self._hf_tokenizer = None
        self._init_tokenizer()

    def _init_tokenizer(self):
        """Attempts to load transformers AutoTokenizer, with graceful offline fallback."""
        try:
            from transformers import AutoTokenizer
            self._hf_tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                local_files_only=False,
                trust_remote_code=True,
            )
            logger.info("Loaded HuggingFace tokenizer for %s", self.model_name)
        except Exception as e:
            logger.info("Tokenizer offline fallback active for %s (%s)", self.model_name, e)
            self._hf_tokenizer = None

    def count_tokens(self, text: str) -> int:
        """Accurately counts tokens in text using HF tokenizer or fast subword estimator."""
        if not text:
            return 0
        if self._hf_tokenizer:
            try:
                tokens = self._hf_tokenizer.encode(text, add_special_tokens=False)
                return len(tokens)
            except Exception:
                pass
        
        # High-accuracy fallback: word + punctuation split + subword length multiplier
        # Average English word is ~1.3 tokens in WordPiece / BPE
        words = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        estimated = 0
        for w in words:
            if len(w) > 6:
                estimated += int(len(w) / 4) + 1
            else:
                estimated += 1
        return max(1, estimated)

    def validate_and_bound(self, text: str, max_limit: Optional[int] = None) -> Tuple[bool, int, str]:
        """Validates if text fits within token limit. If exceeded, safely bounds text.
        
        Returns:
            Tuple[is_within_limit: bool, token_count: int, bounded_text: str]
        """
        limit = max_limit or self.max_tokens
        token_count = self.count_tokens(text)
        if token_count <= limit:
            return True, token_count, text

        # Text exceeds limit: perform bounded truncation
        if self._hf_tokenizer:
            try:
                tokens = self._hf_tokenizer.encode(text, add_special_tokens=False)[:limit]
                truncated = self._hf_tokenizer.decode(tokens, clean_up_tokenization_spaces=True)
                return False, limit, truncated
            except Exception:
                pass

        # Fallback truncation by word boundaries
        words = text.split()
        target_words = int(limit * 0.75)
        truncated = " ".join(words[:target_words])
        final_count = self.count_tokens(truncated)
        return False, final_count, truncated
