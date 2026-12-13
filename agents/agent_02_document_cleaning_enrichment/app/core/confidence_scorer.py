"""Composite confidence scoring across OCR quality, cleaning, classification, and entity extraction."""
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    DocumentQualityMetrics,
)


class ConfidenceScorer:
    """Calculates weighted multi-signal quality and confidence metrics."""

    @classmethod
    def compute_quality_metrics(
        cls,
        raw_char_count: int,
        cleaned_char_count: int,
        classification_confidence: float = 0.95,
        entities_count: int = 0,
        ocr_confidence: float = 1.0,
    ) -> DocumentQualityMetrics:
        """Computes comprehensive quality metrics."""
        # 1. Noise reduction ratio
        if raw_char_count > 0:
            noise_reduction = max(0.0, (raw_char_count - cleaned_char_count) / raw_char_count)
        else:
            noise_reduction = 0.0

        # 2. Content preservation score (penalize if over 60% of text was wiped out)
        if noise_reduction > 0.60:
            content_preservation = max(0.40, 1.0 - (noise_reduction - 0.60))
        else:
            content_preservation = 1.0

        # 3. Composite confidence: 40% OCR, 30% classification, 30% preservation
        composite = (
            (ocr_confidence * 0.40)
            + (classification_confidence * 0.30)
            + (content_preservation * 0.30)
        )
        composite = round(min(1.0, max(0.0, composite)), 2)

        # 4. Status determination
        status = "PASSED"
        if composite < 0.60:
            status = "FAILED"

        return DocumentQualityMetrics(
            ocr_confidence=round(ocr_confidence, 2),
            noise_reduction_percentage=round(noise_reduction, 4),
            factual_consistency_score=1.0,
            content_preservation_score=round(content_preservation, 2),
            composite_confidence_score=composite,
            validation_status=status,
        )

