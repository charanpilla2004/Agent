"""Tests for TextNormalizer, NoiseRemover, and HeaderFooterDetector."""
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.core.header_footer_detector import (
    HeaderFooterDetector,
)
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.core.noise_remover import (
    NoiseRemover,
)
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.core.text_normalizer import (
    TextNormalizer,
)


class TestCleaning(unittest.TestCase):
    """Verifies that cleaning preserves structure while scrubbing noise and boilerplate."""

    def test_whitespace_and_unicode_normalization(self):
        raw = "EMPLOYEE   AGREEMENT\n\n\n\nThis Agreement is made   between ABC Technologies &amp; John. â€”   "
        normalized = TextNormalizer.normalize(raw)
        self.assertNotIn("   ", normalized)
        self.assertNotIn("&amp;", normalized)
        self.assertIn("&", normalized)
        # Check max 2 consecutive newlines
        self.assertNotIn("\n\n\n", normalized)

    def test_noise_and_ocr_removal(self):
        raw = "lnvoice Number: lNV-2026-105\n----------------------------\nTotaI: 118,000\ntech-\nnologies"
        cleaned = NoiseRemover.remove_noise(raw)
        self.assertIn("INV-2026-105", cleaned)
        self.assertIn("Total: 118,000", cleaned)
        self.assertIn("technologies", cleaned)
        self.assertNotIn("----------------------------", cleaned)

    def test_header_footer_and_page_number_detection(self):
        pages = [
            {"page_number": 1, "text": "ABC TECHNOLOGIES ANNUAL REPORT\nRevenue was 10 crore\nPage 1 of 3"},
            {"page_number": 2, "text": "ABC TECHNOLOGIES ANNUAL REPORT\nProfit was 2 crore\nPage 2 of 3"},
            {"page_number": 3, "text": "ABC TECHNOLOGIES ANNUAL REPORT\nExpenses were 8 crore\nPage 3 of 3"},
        ]
        cleaned_pages, boilerplate = HeaderFooterDetector.detect_and_clean_pages(pages, min_page_threshold=2)
        
        # Repeated header should be identified and removed from page bodies
        self.assertTrue(len(boilerplate) >= 1)
        for page_text in cleaned_pages:
            self.assertNotIn("Page 1 of 3", page_text)
            self.assertNotIn("ABC TECHNOLOGIES ANNUAL REPORT", page_text)
            self.assertTrue("crore" in page_text)


if __name__ == "__main__":
    unittest.main()

