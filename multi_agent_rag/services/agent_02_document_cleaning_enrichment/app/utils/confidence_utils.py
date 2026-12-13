"""Confidence scoring and threshold evaluators."""
from typing import Any


class ConfidenceUtils:
    """Calculates weighted confidence scores across extraction and classification."""

    @staticmethod
    def calculate_entity_confidence(source: str, pattern_matched: bool = False, in_context: bool = True) -> float:
        """Determines confidence score for an extracted entity."""
        score = 0.70
        if source == "regex":
            score = 0.95 if pattern_matched else 0.85
        elif source == "spacy":
            score = 0.90 if in_context else 0.75
        elif source == "llm":
            score = 0.92
        elif source == "rule":
            score = 0.88
        return min(1.0, max(0.0, score))

    @staticmethod
    def calculate_classification_confidence(matched_terms: int, total_indicators: int) -> float:
        """Computes confidence score based on indicator density."""
        if total_indicators <= 0:
            return 0.50
        ratio = matched_terms / total_indicators
        return min(0.99, max(0.40, 0.50 + (ratio * 0.49)))

