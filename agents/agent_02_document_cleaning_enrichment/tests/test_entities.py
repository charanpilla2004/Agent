"""Tests for Named Entity Recognition, custom entity patterns, normalization, and resolution."""
import unittest
from agents.agent_02_document_cleaning_enrichment.app.core.custom_entity_extractor import CustomEntityExtractor
from agents.agent_02_document_cleaning_enrichment.app.core.entity_extractor import EntityExtractor
from agents.agent_02_document_cleaning_enrichment.app.core.entity_normalizer import EntityNormalizer
from agents.agent_02_document_cleaning_enrichment.app.core.entity_resolver import EntityResolver
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import EntityCategory


class TestEntities(unittest.TestCase):
    def test_custom_invoice_entity_extraction(self):
        text = "Invoice Number: INV-2026-105 dated 12 November 2026 for Total Amount 118000 INR."
        entities = CustomEntityExtractor.extract_custom_entities(text, page_number=1)
        types = {e.type: e.text for e in entities}
        self.assertIn(EntityCategory.INVOICE_NUMBER, types)
        self.assertIn("INV-2026-105", types[EntityCategory.INVOICE_NUMBER])

    def test_entity_normalization(self):
        norm_date = EntityNormalizer.normalize_date("12 November 2026")
        self.assertEqual(norm_date, "2026-11-12")

        norm_money = EntityNormalizer.normalize_money("118,000.00 INR")
        self.assertEqual(norm_money, "118000.00 INR")

    def test_entity_resolution_clusters(self):
        extractor = EntityExtractor()
        text = (
            "ABC Technologies Pvt Ltd issued an invoice.\n"
            "Later, ABC Technologies received payment confirmation.\n"
            "All services were performed by ABC Technologies."
        )
        entities = extractor.extract_from_page(text, page_number=1)
        resolved = EntityResolver.resolve_entities(entities)
        org_clusters = [r for r in resolved if r.type == EntityCategory.ORGANIZATION]
        self.assertGreaterEqual(len(org_clusters), 1)
        self.assertEqual(org_clusters[0].canonical_name, "ABC Technologies Pvt Ltd")
        self.assertGreaterEqual(org_clusters[0].mention_count, 1)


if __name__ == "__main__":
    unittest.main()

