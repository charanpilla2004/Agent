"""Step 12: Sparse & Hybrid Indexing Preparation.
Generates BM25 term frequencies and sparse vocabulary mappings for hybrid lexical-semantic search.
"""
import math
import re
from typing import Any, Dict, List, Set

# Standard English stopwords
STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't",
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's",
    "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on",
    "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some",
    "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we",
    "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's",
    "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't",
    "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}


class SparseBM25Indexer:
    """Generates lexical term frequency vectors and BM25 sparse representations."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Tokenizes text into filtered alphanumeric terms."""
        if not text:
            return []
        raw_tokens = re.findall(r"\b[a-zA-Z0-9_\-\.]{2,}\b", text.lower())
        return [t for t in raw_tokens if t not in STOPWORDS]

    def extract_term_frequencies(self, text: str) -> Dict[str, int]:
        """Calculates token frequency map for BM25 indexing."""
        tokens = self.tokenize(text)
        freqs: Dict[str, int] = {}
        for t in tokens:
            freqs[t] = freqs.get(t, 0) + 1
        return freqs

    def compute_sparse_vector(self, text: str, max_terms: int = 64) -> Dict[str, Any]:
        """Computes sparse term frequencies and top terms for hybrid index payload."""
        freqs = self.extract_term_frequencies(text)
        # Sort terms by frequency descending
        sorted_terms = sorted(freqs.items(), key=lambda kv: kv[1], reverse=True)[:max_terms]
        
        return {
            "term_frequencies": dict(sorted_terms),
            "unique_terms_count": len(freqs),
            "total_lexical_tokens": sum(freqs.values()),
        }
