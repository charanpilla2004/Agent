"""Tests for relationship extraction, context snippets (evidence), and relational grounding."""
import unittest
from agents.agent_02_document_cleaning_enrichment.app.core.relationship_extractor import RelationshipExtractor
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    EntityCategory,
    ExtractedEntity,
)


class TestRelationshipExtractor(unittest.TestCase):
    def test_invoice_relationships_and_evidence(self):
        text = "Acme Corp issued Invoice INV-9901 with total amount $4,500 due on 2026-12-01."
        entities = [
            ExtractedEntity(text="Acme Corp", type=EntityCategory.ORGANIZATION),
            ExtractedEntity(text="INV-9901", type=EntityCategory.INVOICE_NUMBER),
            ExtractedEntity(text="$4,500", type=EntityCategory.MONEY),
            ExtractedEntity(text="2026-12-01", type=EntityCategory.DATE),
        ]
        triples = RelationshipExtractor.extract_relationships(entities, text)
        self.assertGreaterEqual(len(triples), 3)

        preds = {t.predicate for t in triples}
        self.assertIn("ISSUED_INVOICE", preds)
        self.assertIn("HAS_TOTAL_AMOUNT", preds)
        self.assertIn("HAS_INVOICE_DATE", preds)

        # Ensure evidence context snippet is preserved
        for t in triples:
            self.assertIsNotNone(t.context_snippet)
            self.assertIn("INV-9901", t.context_snippet)

    def test_internship_and_location_relationships(self):
        text = (
            "This is to certify that Mr. MG Aboorvan has completed an Internship with Myblocks.\n"
            "Myblocks is located at Kalapurackal Rd, Vallathol."
        )
        entities = [
            ExtractedEntity(text="MG Aboorvan", type=EntityCategory.PERSON),
            ExtractedEntity(text="Myblocks", type=EntityCategory.ORGANIZATION),
            ExtractedEntity(text="Kalapurackal Rd", type=EntityCategory.LOCATION),
            ExtractedEntity(text="Vallathol", type=EntityCategory.LOCATION),
        ]
        triples = RelationshipExtractor.extract_relationships(entities, text)
        self.assertGreaterEqual(len(triples), 2)

        pred_map = {(t.subject, t.predicate, t.object) for t in triples}
        self.assertIn(("MG Aboorvan", "AFFILIATED_WITH", "Myblocks"), pred_map)
        self.assertIn(("Myblocks", "LOCATED_IN", "Kalapurackal Rd"), pred_map)

        for t in triples:
            self.assertTrue(len(t.context_snippet) > 10)


if __name__ == "__main__":
    unittest.main()
