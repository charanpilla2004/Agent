"""Tests for OCR noise cleaning, broken hyphenation repair, and divider cleanup."""
import unittest
from agents.agent_02_document_cleaning_enrichment.app.core.ocr_noise_cleaner import OcrNoiseCleaner


class TestOcrNoiseCleaning(unittest.TestCase):
    def test_zero_width_and_control_chars(self):
        raw = "Hello\u200B World\uFEFF Test\x07!"
        cleaned = OcrNoiseCleaner.clean_noise(raw)
        self.assertEqual(cleaned, "Hello  World  Test!")

    def test_horizontal_dividers(self):
        raw = "Section A\n------------------\nSection B\n==================\nSection C"
        cleaned = OcrNoiseCleaner.clean_noise(raw)
        self.assertNotIn("------------------", cleaned)
        self.assertNotIn("==================", cleaned)
        self.assertIn("Section A", cleaned)
        self.assertIn("Section B", cleaned)

    def test_hyphenated_linebreak_repair(self):
        raw = "We have high-tech-\nnologies and cloud infra-\nstructure."
        cleaned = OcrNoiseCleaner.clean_noise(raw)
        self.assertIn("technologies", cleaned)
        self.assertIn("infrastructure", cleaned)

    def test_contextual_invoice_ocr_fix(self):
        raw = "lNV-2026-105 with TotaI and lnvoice details"
        cleaned = OcrNoiseCleaner.clean_noise(raw)
        self.assertIn("INV-2026-105", cleaned)
        self.assertIn("Total", cleaned)
        self.assertIn("Invoice", cleaned)


if __name__ == "__main__":
    unittest.main()

