"""Tests for text normalization, HTML cleaning, and duplicate detection."""
import unittest
from agents.agent_02_document_cleaning_enrichment.app.core.text_normalizer import TextNormalizer
from agents.agent_02_document_cleaning_enrichment.app.core.html_cleaner import HtmlCleaner
from agents.agent_02_document_cleaning_enrichment.app.core.duplicate_detector import DuplicateDetector


class TestTextNormalization(unittest.TestCase):
    def test_unicode_and_ligature_normalization(self):
        raw = "The ﬁnal ﬂight had an eﬃcient oﬃce — draft."
        cleaned = TextNormalizer.normalize(raw)
        self.assertIn("final", cleaned)
        self.assertIn("flight", cleaned)
        self.assertIn("efficient", cleaned)
        self.assertIn("office", cleaned)
        self.assertNotIn("ﬁ", cleaned)

    def test_bullet_and_whitespace_normalization(self):
        raw = "• Item 1\n\u2022 Item 2\n\n\n\n- Item 3"
        cleaned = TextNormalizer.normalize(raw)
        self.assertIn("- Item 1", cleaned)
        self.assertIn("- Item 2", cleaned)
        self.assertNotIn("\n\n\n", cleaned)

    def test_html_cleaner(self):
        raw_html = "<div class='container'><p>Invoice <b>#1024</b> &amp; details</p><script>alert('xss')</script></div>"
        cleaned = HtmlCleaner.clean_html(raw_html)
        self.assertIn("Invoice #1024 & details", cleaned)
        self.assertNotIn("<div", cleaned)
        self.assertNotIn("<script", cleaned)
        self.assertNotIn("alert", cleaned)

    def test_duplicate_consecutive_lines(self):
        raw = "Header Line\nHeader Line\nActual Content Line\nFooter Line\nFooter Line"
        cleaned = DuplicateDetector.deduplicate_consecutive_lines(raw)
        lines = cleaned.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], "Header Line")
        self.assertEqual(lines[1], "Actual Content Line")
        self.assertEqual(lines[2], "Footer Line")


if __name__ == "__main__":
    unittest.main()

