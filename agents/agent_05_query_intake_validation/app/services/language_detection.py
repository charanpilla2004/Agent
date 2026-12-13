"""Stage 6: Deterministic Language Detection Service (Zero LLM).
Supports script analysis, mixed-language detection, short-query safety, and optional langdetect.
"""
from dataclasses import dataclass
import re
from typing import Literal, Optional

from agents.agent_05_query_intake_validation.app.core.config import settings
from agents.agent_05_query_intake_validation.app.core.exceptions import UnsupportedLanguageError
from agents.agent_05_query_intake_validation.app.core.logging import logger
from agents.agent_05_query_intake_validation.app.core.metrics import (
    DEPENDENCY_FAILURES_TOTAL,
    UNSUPPORTED_LANGUAGE_TOTAL,
)

try:
    from langdetect import DetectorFactory, detect_langs as _ld_detect_langs
    DetectorFactory.seed = 0
    _HAS_LANGDETECT = True
except Exception:
    _HAS_LANGDETECT = False
    _ld_detect_langs = None

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
    "ar": "Arabic",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "te": "Telugu",
    "ta": "Tamil",
    "bn": "Bengali",
    "und": "Unknown",
}

_STOPWORDS_BY_LANG: dict[str, set[str]] = {
    "en": {
        "the", "is", "are", "was", "were", "what", "which", "who", "whom", "whose", "where",
        "when", "why", "how", "our", "your", "my", "their", "his", "her", "this", "that",
        "these", "those", "for", "from", "with", "about", "policy", "leave", "document",
        "can", "could", "would", "should", "will", "shall", "do", "does", "did", "have",
        "has", "had", "in", "on", "at", "by", "to", "of", "and", "or", "not", "please",
        "explain", "tell", "me", "give", "summary", "details", "show", "find",
    },
    "es": {
        "el", "la", "los", "las", "un", "una", "que", "como", "cual", "donde", "cuando",
        "porque", "por", "para", "con", "sin", "sobre", "nuestra", "nuestro", "politica",
        "es", "son", "esta", "estan", "del", "al", "hola", "gracias", "vacaciones",
    },
    "fr": {
        "le", "la", "les", "un", "une", "des", "est", "sont", "quel", "quelle", "quels",
        "comment", "pourquoi", "ou", "quand", "avec", "sans", "dans", "pour", "sur",
        "notre", "votre", "politique", "bonjour", "merci", "conge", "document",
    },
    "de": {
        "der", "die", "das", "ein", "eine", "ist", "sind", "war", "wie", "was", "wer",
        "wo", "wann", "warum", "mit", "ohne", "fuer", "über", "ueber", "und", "oder",
        "unsere", "unser", "urlaub", "richtlinie", "dokument", "bitte", "danke",
    },
}

_ROMANIZED_HINDI_HINTS = {
    "kya", "hai", "hain", "mera", "hamara", "humara", "chutti", "chhutti", "niyam",
    "batao", "bataiye", "kaise", "kab", "kyun", "kahan", "kripya", "dhanyavaad",
}

_NON_LATIN_RANGES: list[tuple[str, int, int]] = [
    ("hi", 0x0900, 0x097F),  # Devanagari
    ("bn", 0x0980, 0x09FF),  # Bengali
    ("ta", 0x0B80, 0x0BFF),  # Tamil
    ("te", 0x0C00, 0x0C7F),  # Telugu
    ("ar", 0x0600, 0x06FF),  # Arabic
    ("ru", 0x0400, 0x04FF),  # Cyrillic
    ("ja", 0x3040, 0x30FF),  # Hiragana + Katakana
    ("ko", 0xAC00, 0xD7AF),  # Hangul
    ("zh", 0x4E00, 0x9FFF),  # CJK Unified Ideographs
]


@dataclass(frozen=True)
class LanguageDetectionResult:
    """Result of deterministic language identification."""

    language: str
    language_name: str
    confidence: float
    language_status: Literal["SUPPORTED", "UNSUPPORTED", "UNKNOWN", "MIXED_SUPPORTED"]
    detected_languages: tuple[str, ...] = ()


class LanguageDetectionService:
    """Deterministic language detector combining Unicode script analysis, heuristics, and optional langdetect."""

    def __init__(
        self,
        supported_languages: set[str] | None = None,
        min_detect_chars: int | None = None,
        min_confidence: float | None = None,
        allow_short_unknown: bool | None = None,
        allow_mixed: bool | None = None,
        reject_unsupported: bool | None = None,
    ):
        self.supported_languages = (
            supported_languages if supported_languages is not None else settings.supported_languages_set
        )
        self.min_detect_chars = settings.MIN_LANG_DETECT_CHARS if min_detect_chars is None else min_detect_chars
        self.min_confidence = settings.MIN_LANG_CONFIDENCE if min_confidence is None else min_confidence
        self.allow_short_unknown = (
            settings.ALLOW_SHORT_QUERY_UNKNOWN if allow_short_unknown is None else allow_short_unknown
        )
        self.allow_mixed = settings.ALLOW_MIXED_LANGUAGE if allow_mixed is None else allow_mixed
        self.reject_unsupported = (
            settings.REJECT_UNSUPPORTED_LANGUAGE if reject_unsupported is None else reject_unsupported
        )

    @staticmethod
    def _count_scripts(text: str) -> tuple[dict[str, int], int]:
        counts: dict[str, int] = {}
        latin_count = 0
        for ch in text:
            if not ch.isalpha():
                continue
            cp = ord(ch)
            matched = False
            for lang, start, end in _NON_LATIN_RANGES:
                if start <= cp <= end:
                    counts[lang] = counts.get(lang, 0) + 1
                    matched = True
                    break
            if not matched and ((0x0041 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F)):
                latin_count += 1
        return counts, latin_count

    @staticmethod
    def _score_latin_language(text: str) -> tuple[str, float]:
        words = re.findall(r"[a-zA-ZÀ-ÿ]+", text.lower())
        if not words:
            return "und", 0.0

        # Check romanized Hindi first (Hinglish / code-switched)
        hindi_hits = sum(1 for w in words if w in _ROMANIZED_HINDI_HINTS)
        if hindi_hits >= 2 or (hindi_hits == 1 and len(words) <= 4):
            return "hi", min(0.95, 0.6 + 0.1 * hindi_hits)

        scores: dict[str, int] = {}
        for lang, sw in _STOPWORDS_BY_LANG.items():
            scores[lang] = sum(3 for w in words if w in sw)

        # Gentle accent clues for Romance / German (do not override English stopwords on loanwords like café)
        if any(c in text for c in "ñáéíóú¿¡"):
            scores["es"] = scores.get("es", 0) + 1
        if any(c in text for c in "àâçèêëîïôùûüœ"):
            scores["fr"] = scores.get("fr", 0) + 1
        if any(c in text for c in "äöüß"):
            scores["de"] = scores.get("de", 0) + 1

        best_lang = max(scores, key=lambda k: scores[k])
        best_hits = scores[best_lang]

        if best_hits > 0:
            total_hits = sum(scores.values())
            ratio = best_hits / max(total_hits, 1)
            conf = min(0.99, 0.60 + 0.08 * best_hits * ratio)
            return best_lang, round(conf, 3)

        # Optional langdetect fallback for Latin text without stopword hits
        if _HAS_LANGDETECT and _ld_detect_langs is not None:
            preds = _ld_detect_langs(text)
            if preds:
                top = preds[0]
                return str(top.lang).lower(), round(float(top.prob), 3)

        # Pure ASCII letters with technical/English nouns fallback
        if all(ord(c) < 128 for c in text if c.isalpha()):
            return "en", 0.65
        return "und", 0.3

    def _raw_detect(self, text: str) -> tuple[str, float, tuple[str, ...]]:
        script_counts, latin_count = self._count_scripts(text)
        total_alpha = latin_count + sum(script_counts.values())

        # Very short / symbol-only queries should not be falsely classified
        words = re.findall(r"\w+", text, re.UNICODE)
        if total_alpha == 0:
            return "und", 0.0, ()

        # Pure non-Latin script works reliably even on short queries (e.g. "छुट्टी नीति")
        if script_counts and latin_count == 0:
            dom = max(script_counts, key=lambda k: script_counts[k])
            conf = round(script_counts[dom] / max(total_alpha, 1), 3)
            detected = tuple(sorted(script_counts.keys(), key=lambda k: script_counts[k], reverse=True))
            return dom, max(0.85, conf), detected

        if len(text.strip()) < self.min_detect_chars and len(words) < 2 and not script_counts:
            return "und", 0.0, ()

        detected_langs: list[tuple[str, float]] = []
        for lang, cnt in script_counts.items():
            detected_langs.append((lang, cnt / max(total_alpha, 1)))

        if latin_count > 0:
            latin_lang, latin_conf = self._score_latin_language(text)
            if latin_lang != "und":
                detected_langs.append((latin_lang, (latin_count / max(total_alpha, 1)) * latin_conf))

        if not detected_langs:
            return "und", 0.0, ()

        detected_langs.sort(key=lambda item: item[1], reverse=True)
        primary_lang, primary_score = detected_langs[0]
        ordered_codes = tuple(dict.fromkeys(code for code, _ in detected_langs))
        return primary_lang, round(min(0.99, max(0.5, primary_score)), 3), ordered_codes

    def detect(self, query: str) -> LanguageDetectionResult:
        """Detects language and enforces configured supported-language policy."""
        try:
            lang, conf, detected_codes = self._raw_detect(query)
        except Exception as exc:
            DEPENDENCY_FAILURES_TOTAL.labels(dependency="language_detector").inc()
            logger.warning("Language detector error, defaulting to UNKNOWN: %s", exc)
            return LanguageDetectionResult(
                language="und",
                language_name="Unknown",
                confidence=0.0,
                language_status="UNKNOWN",
                detected_languages=(),
            )

        if lang == "und" or conf < 0.35:
            if self.allow_short_unknown:
                return LanguageDetectionResult(
                    language="und",
                    language_name="Unknown",
                    confidence=conf,
                    language_status="UNKNOWN",
                    detected_languages=detected_codes,
                )

        # Mixed-language handling
        is_mixed = len(detected_codes) > 1
        any_supported = any(code in self.supported_languages for code in detected_codes)
        if is_mixed and any_supported and self.allow_mixed:
            chosen = lang if lang in self.supported_languages else next(
                c for c in detected_codes if c in self.supported_languages
            )
            return LanguageDetectionResult(
                language=chosen,
                language_name=LANGUAGE_NAMES.get(chosen, chosen.upper()),
                confidence=conf,
                language_status="MIXED_SUPPORTED",
                detected_languages=detected_codes,
            )

        if lang in self.supported_languages:
            return LanguageDetectionResult(
                language=lang,
                language_name=LANGUAGE_NAMES.get(lang, lang.upper()),
                confidence=conf,
                language_status="SUPPORTED",
                detected_languages=detected_codes,
            )

        UNSUPPORTED_LANGUAGE_TOTAL.labels(language_status="UNSUPPORTED").inc()
        if self.reject_unsupported and conf >= self.min_confidence:
            raise UnsupportedLanguageError(
                code="UNSUPPORTED_LANGUAGE",
                message=f"Language '{LANGUAGE_NAMES.get(lang, lang)}' ({lang}) is not supported.",
                details={
                    "detected_language": lang,
                    "confidence": conf,
                    "supported_languages": sorted(self.supported_languages),
                },
            )

        return LanguageDetectionResult(
            language=lang,
            language_name=LANGUAGE_NAMES.get(lang, lang.upper()),
            confidence=conf,
            language_status="UNSUPPORTED",
            detected_languages=detected_codes,
        )
