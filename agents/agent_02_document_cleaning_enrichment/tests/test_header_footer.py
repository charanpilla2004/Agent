"""Tests for header, footer, and page number detection across pages."""
import unittest
from agents.agent_02_document_cleaning_enrichment.app.core.header_footer_detector import HeaderFooterDetector


class TestHeaderFooter(unittest.TestCase):
    def test_strip_page_numbers_and_confidentiality(self):
        pages = [
            {
                "page_number": 1,
                "text": "ACME Corporation Annual Report\nConfidential - Internal Use Only\nRevenue grew by 20%.\nPage 1 of 2",
            },
            {
                "page_number": 2,
                "text": "ACME Corporation Annual Report\nConfidential - Internal Use Only\nOperating costs remained stable.\nPage 2 of 2",
            },
        ]
        cleaned_pages, boilerplate = HeaderFooterDetector.detect_and_clean_pages(pages)
        self.assertEqual(len(cleaned_pages), 2)
        # Headers & footers should be stripped
        for page_text in cleaned_pages:
            self.assertNotIn("Page 1 of 2", page_text)
            self.assertNotIn("Page 2 of 2", page_text)
            self.assertNotIn("Confidential - Internal Use Only", page_text)
            self.assertNotIn("ACME Corporation Annual Report", page_text)

        self.assertIn("Revenue grew by 20%.", cleaned_pages[0])
        self.assertIn("Operating costs remained stable.", cleaned_pages[1])


if __name__ == "__main__":
    unittest.main()

