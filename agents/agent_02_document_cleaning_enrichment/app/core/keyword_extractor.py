"""Keyword and keyphrase extraction using statistical frequency and phrase co-occurrence."""
import math
import re
from collections import Counter


class KeywordExtractor:
    """Extracts salient domain keywords and multi-word keyphrases from document text."""

    STOPWORDS = {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
        "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
        "by", "can", "did", "do", "does", "doing", "don", "down", "during", "each", "few", "for",
        "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
        "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
        "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
        "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she",
        "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves",
        "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until",
        "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
        "why", "with", "would", "you", "your", "yours", "yourself", "yourselves", "page", "total",
    }

    PHRASE_DELIMITERS = re.compile(r"[,;:\.\t\n\(\)\-\[\]\"\'\?!]")

    @classmethod
    def extract_keywords(cls, text: str, max_keywords: int = 10) -> list[str]:
        """Extracts top scored multi-word keyphrases and single domain terms."""
        if not text:
            return []

        # 1. Break text into candidate phrases using punctuation delimiters
        raw_phrases = cls.PHRASE_DELIMITERS.split(text.lower())
        candidate_phrases: list[list[str]] = []

        for p in raw_phrases:
            words = [re.sub(r"[^\w]", "", w) for w in p.split()]
            current_phrase: list[str] = []
            for w in words:
                if w and len(w) > 2 and w not in cls.STOPWORDS and not w.isdigit():
                    current_phrase.append(w)
                else:
                    if current_phrase:
                        candidate_phrases.append(current_phrase)
                        current_phrase = []
            if current_phrase:
                candidate_phrases.append(current_phrase)

        # 2. Compute Word Frequencies and Degrees (RAKE method)
        word_freq = Counter()
        word_degree = Counter()

        for phrase in candidate_phrases:
            degree = len(phrase) - 1
            for word in phrase:
                word_freq[word] += 1
                word_degree[word] += degree

        if not word_freq:
            return []

        # 3. Compute Word Scores = (word_degree + word_freq) / word_freq
        word_scores = {
            w: (word_degree[w] + word_freq[w]) / word_freq[w] for w in word_freq
        }

        # 4. Score Candidate Phrases
        phrase_scores: dict[str, float] = {}
        for phrase in candidate_phrases:
            phrase_str = " ".join(phrase)
            if len(phrase_str) > 3 and not phrase_str.isdigit():
                score = sum(word_scores[w] for w in phrase)
                phrase_scores[phrase_str] = max(phrase_scores.get(phrase_str, 0), score)

        # 5. Return top distinct ranked keyphrases
        sorted_phrases = sorted(phrase_scores.items(), key=lambda item: item[1], reverse=True)
        return [p[0] for p in sorted_phrases[:max_keywords]]

