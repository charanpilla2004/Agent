"""Unicode-aware Word, N-Gram, Positional & Identifier-Preserving Tokenizer."""
import re
import unicodedata
from typing import Dict, List, Tuple

from agents.agent_09_sparse_retrieval.app.nlp.identifier_extractor import IdentifierExtractor

# Matches endpoints, dotted clauses, hyphenated/underscored codes, currency/version tokens, or Unicode words
_TOKEN_RE = re.compile(
    r"/(?:[a-zA-Z0-9_\-\.]+(?:/[a-zA-Z0-9_\-\.]+)*)"
    r"|[^\W_]+(?:[-._/][^\W_]+)*",
    re.UNICODE,
)


class LexicalTokenizer:
    """Produces word tokens, positions, character n-grams, and word n-grams cleanly."""

    @staticmethod
    def tokenize_with_positions(
        text: str,
        *,
        lowercase: bool = True,
        split_hyphens: bool = True,
    ) -> List[Tuple[str, int]]:
        """Tokenizes Unicode text into (token, position) while keeping compound identifiers intact."""
        if not text:
            return []

        normalized_text = unicodedata.normalize("NFC", text)
        # Stitch hyphenated identifiers split across newlines before scanning
        stitched = IdentifierExtractor.stitch_split_identifiers(normalized_text)
        extracted_ids = {m.normalized.lower(): m for m in IdentifierExtractor.extract(stitched)}

        results: List[Tuple[str, int]] = []
        pos = 0
        for m in _TOKEN_RE.finditer(stitched):
            raw_tok = m.group(0).strip(".,;:!?\"'()[]{}")
            if not raw_tok:
                continue
            tok = raw_tok.lower() if lowercase else raw_tok
            results.append((tok, pos))
            pos += 1

            # Split hyphenated non-identifier compound words (e.g. 'leave-management')
            if split_hyphens and "-" in tok and tok.lower() not in extracted_ids:
                sub_parts = [p for p in tok.split("-") if p and p != tok]
                if sub_parts and not any(p.isdigit() for p in sub_parts):
                    for sp in sub_parts:
                        results.append((sp, pos))
                        pos += 1
        return results

    @staticmethod
    def tokenize(text: str, *, lowercase: bool = True) -> List[str]:
        return [tok for tok, _ in LexicalTokenizer.tokenize_with_positions(text, lowercase=lowercase)]

    @staticmethod
    def build_inverted_positions(
        text: str,
        *,
        lowercase: bool = True,
    ) -> Tuple[Dict[str, List[int]], int]:
        pairs = LexicalTokenizer.tokenize_with_positions(text, lowercase=lowercase)
        pos_map: Dict[str, List[int]] = {}
        for tok, pos in pairs:
            pos_map.setdefault(tok, []).append(pos)
        return pos_map, len(pairs)

    @staticmethod
    def char_ngrams(term: str, min_n: int = 3, max_n: int = 4) -> List[str]:
        clean = term.strip().lower()
        if len(clean) < min_n:
            return [clean] if clean else []
        grams: List[str] = []
        for n in range(min_n, min(max_n, len(clean)) + 1):
            for i in range(0, len(clean) - n + 1):
                grams.append(clean[i : i + n])
        return grams

    @staticmethod
    def word_ngrams(tokens: List[str], n: int = 2) -> List[str]:
        if len(tokens) < n or n < 2:
            return []
        return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
