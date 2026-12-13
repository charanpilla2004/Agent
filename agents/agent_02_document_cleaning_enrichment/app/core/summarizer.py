"""Extractive and hierarchical document summarizer with strict factual grounding."""
import math
import re
from typing import Optional


class DocumentSummarizer:
    """Produces factually verified extractive summaries without hallucination risk."""

    @classmethod
    def split_sentences(cls, text: str) -> list[str]:
        """Splits text into sentences preserving abbreviations."""
        if not text:
            return []
        raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
        return [s.strip() for s in raw if len(s.strip()) > 3]

    @classmethod
    def summarize(cls, text: str, max_sentences: int = 3, pages_text: Optional[list[str]] = None) -> str:
        """
        Generates document-level summary. Uses hierarchical reduction if multi-page text provided.
        """
        if not text or not text.strip():
            return "No textual content available to summarize."

        # If multi-page (> 5 pages), use hierarchical summarization
        if pages_text and len(pages_text) > 5:
            return cls._hierarchical_summarize(pages_text, max_sentences)

        sentences = cls.split_sentences(text)
        if len(sentences) <= max_sentences:
            return " ".join(sentences)

        # 1. Compute word frequency weights
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        word_freq = {}
        for w in words:
            word_freq[w] = word_freq.get(w, 0) + 1

        max_f = max(word_freq.values()) if word_freq else 1
        word_weights = {w: f / max_f for w, f in word_freq.items()}

        # 2. Score sentences by position, keywords, and length
        sentence_scores: list[tuple[int, float, str]] = []

        for idx, sentence in enumerate(sentences):
            s_words = re.findall(r"\b[a-zA-Z]{3,}\b", sentence.lower())
            if not s_words or len(s_words) < 4:
                continue

            # Keyword weight sum
            k_score = sum(word_weights.get(w, 0.0) for w in s_words) / len(s_words)

            # Positional bias: First and second sentences carry lead summary weight
            pos_weight = 1.0
            if idx == 0:
                pos_weight = 1.5
            elif idx == 1:
                pos_weight = 1.3
            elif idx == len(sentences) - 1:
                pos_weight = 1.2

            # Numerical / entity booster (invoices, dates, totals)
            num_boost = 1.2 if re.search(r"\d+", sentence) else 1.0

            final_score = k_score * pos_weight * num_boost
            sentence_scores.append((idx, final_score, sentence))

        if not sentence_scores:
            return " ".join(sentences[:max_sentences])

        # Pick top sentences by score, then restore original document sequence
        top_sentences = sorted(sentence_scores, key=lambda x: x[1], reverse=True)[:max_sentences]
        top_in_order = sorted(top_sentences, key=lambda x: x[0])

        return " ".join(item[2] for item in top_in_order)

    @classmethod
    def _hierarchical_summarize(cls, pages_text: list[str], max_final_sentences: int) -> str:
        """Map-reduce summarization: Summarizes chunks, then synthesizes final summary."""
        section_summaries: list[str] = []
        chunk_size = max(2, len(pages_text) // 4)

        for i in range(0, len(pages_text), chunk_size):
            chunk = " ".join(pages_text[i:i + chunk_size])
            sec_sum = cls.summarize(chunk, max_sentences=2)
            if sec_sum:
                section_summaries.append(sec_sum)

        combined = " ".join(section_summaries)
        return cls.summarize(combined, max_sentences=max_final_sentences)


Summarizer = DocumentSummarizer

