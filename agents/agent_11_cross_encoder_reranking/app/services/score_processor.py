"""Score Processor Preserving Raw Logits & Optional Sigmoid Scaling separately from Retrieval Scores."""
import math
from typing import Optional, Tuple


class ScoreProcessor:
    """Processes model logits safely without mutating or conflating original retrieval scores."""

    @staticmethod
    def sigmoid(raw_logit: float) -> float:
        # Clamp exponent cleanly to prevent float overflow on large negative logits
        clamped = max(-60.0, min(60.0, float(raw_logit)))
        return round(1.0 / (1.0 + math.exp(-clamped)), 6)

    @classmethod
    def process(
        cls,
        raw_score: Optional[float],
        *,
        apply_sigmoid: bool = True,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Returns (raw_score, normalized_sigmoid_score) or (None, None) for unscored candidates."""
        if raw_score is None:
            return None, None
        if math.isnan(raw_score) or math.isinf(raw_score):
            return None, None
        raw_rounded = round(float(raw_score), 6)
        norm = cls.sigmoid(raw_rounded) if apply_sigmoid else raw_rounded
        return raw_rounded, norm
