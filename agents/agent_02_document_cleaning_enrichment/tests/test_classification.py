"""Tests for document classification and language detection."""
import unittest
from agents.agent_02_document_cleaning_enrichment.app.core.document_classifier import DocumentClassifier
from agents.agent_02_document_cleaning_enrichment.app.core.language_detector import LanguageDetector


class TestClassification(unittest.TestCase):
    def test_invoice_classification(self):
        invoice_text = (
            "TAX INVOICE\n"
            "Invoice No: INV-2026-105\n"
            "Date: 12 November 2026\n"
            "Bill To: XYZ Solutions Pvt Ltd\n"
            "GSTIN: 27AABCU9603R1ZN\n"
            "Subtotal: 100000 INR\n"
            "Total Amount: 118000 INR\n"
        )
        res = DocumentClassifier.classify(invoice_text)
        self.assertEqual(res.document_type, "INVOICE")
        self.assertEqual(res.domain, "FINANCE")
        self.assertGreaterEqual(res.confidence, 0.80)
        self.assertEqual(res.language, "en")

    def test_contract_classification(self):
        contract_text = (
            "MASTER SERVICES AGREEMENT\n"
            "This Agreement is made by and between Company A and Company B.\n"
            "Terms and Conditions:\n"
            "1. Confidentiality: Each party agrees to maintain secrecy.\n"
            "2. Governing Law: This agreement shall be governed by jurisdiction.\n"
        )
        res = DocumentClassifier.classify(contract_text)
        self.assertEqual(res.document_type, "CONTRACT")
        self.assertEqual(res.domain, "LEGAL")

    def test_language_detection(self):
        lang, conf = LanguageDetector.detect("This is a standard English corporate document.")
        self.assertEqual(lang, "en")
        self.assertGreaterEqual(conf, 0.80)


if __name__ == "__main__":
    unittest.main()

