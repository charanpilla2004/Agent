"""Tests for quality validation, composite confidence scoring, and PII detection."""
import unittest
from agents.agent_02_document_cleaning_enrichment.app.core.confidence_scorer import ConfidenceScorer
from agents.agent_02_document_cleaning_enrichment.app.core.pii_detector import PiiDetector
from agents.agent_02_document_cleaning_enrichment.app.core.quality_validator import QualityValidator
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    EntityCategory,
    ExtractedEntity,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    DocumentClassification,
)


class TestQuality(unittest.TestCase):
    def test_pii_detection_and_redaction(self):
        text = "Contact john.doe@example.com or call +1-555-123-4567 for support. SSN: 123-45-6789."
        res = PiiDetector.detect_pii(text)
        self.assertTrue(res.has_pii)
        self.assertIn("EMAIL", res.detected_types)
        self.assertIn("PHONE", res.detected_types)
        self.assertIn("SSN", res.detected_types)

        masked = PiiDetector.mask_text(text)
        self.assertIn("[REDACTED_EMAIL]", masked)
        self.assertIn("[REDACTED_PHONE]", masked)
        self.assertIn("[REDACTED_SSN]", masked)
        self.assertNotIn("john.doe@example.com", masked)

    def test_confidence_scorer(self):
        metrics = ConfidenceScorer.compute_quality_metrics(
            raw_char_count=1000,
            cleaned_char_count=950,
            classification_confidence=0.95,
            ocr_confidence=0.98,
        )
        self.assertEqual(metrics.validation_status, "PASSED")
        self.assertGreater(metrics.composite_confidence_score, 0.85)

    def test_quality_validator_evidence_check(self):
        orig_text = "Acme Corp agreement with XYZ LLC."
        cleaned_text = "Acme Corp agreement with XYZ LLC."
        classification = DocumentClassification(
            document_type="CONTRACT", domain="LEGAL", confidence=0.90, language="en", language_confidence=0.98
        )
        entities = [
            ExtractedEntity(
                text="Acme Corp",
                type=EntityCategory.ORGANIZATION,
                page=1,
                start_char=0,
                end_char=9,
            ),
            ExtractedEntity(
                text="Hallucinated Corp",
                type=EntityCategory.ORGANIZATION,
                page=1,
                start_char=50,
                end_char=67,
            ),
        ]
        metrics = QualityValidator.validate(orig_text, cleaned_text, classification, entities)
        # One entity existed, one was not in text
        self.assertEqual(metrics.factual_consistency_score, 0.50)


if __name__ == "__main__":
    unittest.main()

