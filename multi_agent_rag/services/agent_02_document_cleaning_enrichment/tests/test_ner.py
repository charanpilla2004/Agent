"""Unit tests for Named Entity Recognition and Entity Resolution."""
import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.core.entity_extractor import EntityExtractor
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.core.entity_resolver import EntityResolver
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    EntityCategory,
    ExtractedEntity,
)
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.schemas.output_schema import CleanPage
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.services.ner_service import NERService


class TestNER(unittest.TestCase):

    def setUp(self):
        self.extractor = EntityExtractor()
        self.ner_service = NERService()

    def test_invoice_entity_extraction(self):
        sample = (
            "ABC TECHNOLOGIES PVT LTD INVOICE Invoice Number: INV-2026-105 Date: 12 November 2026 "
            "ABC TECHNOLOGIES PVT LTD Hyderabad, Telangana Bill To: XYZ Solutions Pvt Ltd "
            "Item: Software Development Quantity: 2 Price: 50000 GST: 18% Total: 118000"
        )
        entities = self.extractor.extract_from_page(sample, page_number=1)
        
        # Verify invoice number
        inv_ents = [e for e in entities if e.type == EntityCategory.INVOICE_NUMBER]
        self.assertTrue(len(inv_ents) >= 1)
        self.assertIn("INV-2026-105", [e.text for e in inv_ents])

        # Verify organizations
        org_ents = [e.text for e in entities if e.type == EntityCategory.ORGANIZATION]
        self.assertTrue(any("ABC TECHNOLOGIES" in o for o in org_ents))
        self.assertTrue(any("XYZ Solutions" in o for o in org_ents))

        # Verify monetary amounts
        money_ents = [e for e in entities if e.type == EntityCategory.MONEY]
        self.assertTrue(len(money_ents) >= 2)
        norm_amounts = [str(e.normalized_value) for e in money_ents]
        self.assertTrue("50000" in norm_amounts or any("50000" in e.text for e in money_ents))
        self.assertTrue("118000" in norm_amounts or any("118000" in e.text for e in money_ents))

        # Verify date
        date_ents = [e.text for e in entities if e.type == EntityCategory.DATE]
        self.assertTrue(any("12 November 2026" in d for d in date_ents))

    def test_tax_id_and_po_extraction(self):
        text = "Purchase Order No: PO-884210 GSTIN: 29AAAAA0000A1Z5 Total: $4,500.00"
        entities = self.extractor.extract_from_page(text, page_number=1)

        po_ents = [e for e in entities if e.type == EntityCategory.PURCHASE_ORDER]
        self.assertEqual(len(po_ents), 1)
        self.assertEqual(po_ents[0].text, "PO-884210")

        gst_ents = [e for e in entities if e.type == EntityCategory.TAX_ID]
        self.assertEqual(len(gst_ents), 1)
        self.assertEqual(gst_ents[0].text, "29AAAAA0000A1Z5")

    def test_entity_resolution_and_deduplication(self):
        page1 = CleanPage(
            page_number=1,
            text="ABC Technologies Pvt Ltd agreed to supply software.",
        )
        page2 = CleanPage(
            page_number=2,
            text="Payment shall be made to ABC Technologies Pvt Ltd in full.",
        )

        all_ents, resolved = self.ner_service.process_entities([page1, page2])
        self.assertEqual(len(all_ents), 2)
        
        # Verify deduplication into single canonical entity
        org_resolved = [r for r in resolved if r.type == EntityCategory.ORGANIZATION]
        self.assertEqual(len(org_resolved), 1)
        self.assertEqual(org_resolved[0].canonical_name, "ABC Technologies Pvt Ltd")
        self.assertEqual(org_resolved[0].mention_count, 2)
        self.assertEqual(org_resolved[0].pages, [1, 2])

    def test_character_offsets_and_verification(self):
        text = "The employee shall receive a salary of Rs. 80,000 per month."
        entities = self.extractor.extract_from_page(text, page_number=1)
        money = next(e for e in entities if e.type == EntityCategory.MONEY)
        
        self.assertIsNotNone(money.start)
        self.assertIsNotNone(money.end)
        self.assertEqual(text[money.start:money.end], money.text)
        self.assertTrue(money.verified)


if __name__ == "__main__":
    unittest.main()

