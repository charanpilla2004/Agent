"""Unicode NFC, Negation-Safe Stopword Handling, Lemmatization & Query Normalizer."""
from dataclasses import dataclass
import re
import unicodedata
from typing import List, Optional

from agents.agent_09_sparse_retrieval.app.core.constants import NEGATION_WORDS, STANDARD_STOPWORDS
from agents.agent_09_sparse_retrieval.app.nlp.identifier_extractor import IdentifierExtractor
from agents.agent_09_sparse_retrieval.app.nlp.tokenizer import LexicalTokenizer

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS_RE = re.compile(r"\s+")

_SPACY_NLP = None
_SPACY_LOAD_ATTEMPTED = False


def _get_spacy_nlp():
    global _SPACY_NLP, _SPACY_LOAD_ATTEMPTED
    if _SPACY_LOAD_ATTEMPTED:
        return _SPACY_NLP
    _SPACY_LOAD_ATTEMPTED = True
    try:
        import spacy
        _SPACY_NLP = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    except Exception:
        _SPACY_NLP = None
    return _SPACY_NLP


def lightweight_stem(word: str) -> str:
    """Conservative suffix stemmer preserving short terms & identifiers."""
    w = word.lower()
    if len(w) <= 4 or any(c.isdigit() for c in w) or "-" in w or "." in w:
        return w
    for suf in ("ations", "ation", "ments", "ment", "ness", "ings", "ing", "ies", "ied", "ers", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf in ("ies", "ied"):
                return w[:-len(suf)] + "y"
            return w[:-len(suf)]
    return w


@dataclass(frozen=True)
class NormalizedQueryResult:
    original_query: str
    normalized_query: str
    tokens: List[str]
    filtered_tokens: List[str]
    lemmas: List[str]
    negation_tokens: List[str]
    preserved_identifiers: List[str]


class QueryNormalizer:
    """Preserves original query formatting while generating safe normalized lexical forms."""

    @staticmethod
    def normalize(
        query: str,
        *,
        language: str = "en",
        remove_stopwords: bool = True,
        apply_lemmatization: bool = True,
    ) -> NormalizedQueryResult:
        orig = query or ""
        nfc = unicodedata.normalize("NFC", orig)
        cleaned = _CONTROL_RE.sub("", nfc)
        cleaned = _WS_RE.sub(" ", cleaned).strip()

        ids = IdentifierExtractor.extract(cleaned)
        id_originals = [m.original for m in ids]
        id_lowers = {m.normalized.lower() for m in ids} | {m.original.lower() for m in ids}

        raw_tokens = LexicalTokenizer.tokenize(cleaned, lowercase=True)
        filtered: List[str] = []
        negations: List[str] = []

        for tok in raw_tokens:
            if tok in NEGATION_WORDS:
                negations.append(tok)
                filtered.append(tok)
                continue
            if tok in id_lowers or len(tok) <= 3 and any(ch.isdigit() for ch in tok):
                filtered.append(tok)
                continue
            if remove_stopwords and tok in STANDARD_STOPWORDS:
                continue
            filtered.append(tok)

        lemmas: List[str] = []
        if apply_lemmatization and language.lower().startswith("en") and filtered:
            nlp = _get_spacy_nlp()
            lemma_map = {}
            if nlp is not None:
                doc = nlp(" ".join(t for t in filtered if t not in id_lowers))
                for t in doc:
                    lemma_map[t.text.lower()] = t.lemma_.lower()
            for tok in filtered:
                if tok in id_lowers or tok in NEGATION_WORDS:
                    lemmas.append(tok)
                else:
                    lemmas.append(lemma_map.get(tok, lightweight_stem(tok)))
        else:
            lemmas = [t if t in id_lowers or t in NEGATION_WORDS else lightweight_stem(t) for t in filtered]

        return NormalizedQueryResult(
            original_query=orig,
            normalized_query=cleaned,
            tokens=raw_tokens,
            filtered_tokens=filtered,
            lemmas=lemmas,
            negation_tokens=negations,
            preserved_identifiers=id_originals,
        )
