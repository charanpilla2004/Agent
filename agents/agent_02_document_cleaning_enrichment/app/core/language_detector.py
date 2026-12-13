"""Language identification based on Unicode script analysis and vocabulary heuristics."""
import re


class LanguageDetector:
    """Identifies document language and script without heavy external model dependencies."""

    # Unicode script ranges
    DEVANAGARI_RANGE = re.compile(r"[\u0900-\u097F]")
    TELUGU_RANGE = re.compile(r"[\u0C00-\u0C7F]")
    TAMIL_RANGE = re.compile(r"[\u0B80-\u0BFF]")
    ARABIC_RANGE = re.compile(r"[\u0600-\u06FF]")
    CJK_RANGE = re.compile(r"[\u4E00-\u9FFF]")
    LATIN_RANGE = re.compile(r"[a-zA-Z]")

    # Common English functional words
    ENGLISH_STOPWORDS = {"the", "and", "is", "of", "to", "in", "for", "with", "this", "that", "by", "from"}

    @classmethod
    def detect(cls, text: str) -> tuple[str, float]:
        """
        Detects primary language code and confidence.
        Returns:
            Tuple of (iso_code, confidence_score)
        """
        if not text or len(text.strip()) == 0:
            return "en", 0.50

        total_sample = text[:3000]

        # 1. Script checks
        if len(cls.DEVANAGARI_RANGE.findall(total_sample)) > 30:
            return "hi", 0.95
        if len(cls.TELUGU_RANGE.findall(total_sample)) > 30:
            return "te", 0.95
        if len(cls.TAMIL_RANGE.findall(total_sample)) > 30:
            return "ta", 0.95
        if len(cls.ARABIC_RANGE.findall(total_sample)) > 30:
            return "ar", 0.95
        if len(cls.CJK_RANGE.findall(total_sample)) > 30:
            return "zh", 0.95

        # 2. Latin script vocabulary check
        words = set(re.findall(r"\b[a-zA-Z]{2,}\b", total_sample.lower()))
        if words:
            en_matches = len(words.intersection(cls.ENGLISH_STOPWORDS))
            if en_matches >= 3:
                return "en", 0.98
            return "en", 0.85

        return "en", 0.70

