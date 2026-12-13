"""End-to-End integration test for Agent 01 Ingestion and Agent 02 Cleaning & Enrichment."""
import unittest
from pathlib import Path

from agents.agent_02_document_cleaning_enrichment.interface import Agent02Interface
from multi_agent_rag.shared.common.constants import ContentElementType, PipelineType
from shared.schemas.manifest import (
    BoundingBox,
    DocumentManifest,
    ElementReference,
    ExtractionQualityMetrics,
    PageManifest,
    StorageArtifacts,
)


class TestPipelineE2E(unittest.TestCase):
    def test_agent_01_to_agent_02_handoff(self):
        """Simulates DocumentManifest emitted by Agent 01 and verifies Agent 02 enrichment pipeline."""
        sample_doc_id = "test_doc_inv_2026_999"

        elements = [
            ElementReference(
                element_id="el_001",
                page_number=1,
                reading_order_index=0,
                element_type=ContentElementType.HEADER,
                text="TAX INVOICE",
                confidence=1.0,
            ),
            ElementReference(
                element_id="el_002",
                page_number=1,
                reading_order_index=1,
                element_type=ContentElementType.PARAGRAPH,
                text="Invoice Number: INV-2026-999\nDate: 15 November 2026",
                confidence=0.98,
            ),
            ElementReference(
                element_id="el_003",
                page_number=1,
                reading_order_index=2,
                element_type=ContentElementType.PARAGRAPH,
                text="Vendor: Global Cloud Systems Pvt Ltd\nClient / Bill To: Apex Data Corp\nGSTIN: 36AABCU9603R1ZN",
                confidence=0.97,
            ),
            ElementReference(
                element_id="el_004",
                page_number=1,
                reading_order_index=3,
                element_type=ContentElementType.PARAGRAPH,
                text="Total Amount: 245000.00 INR\nScope: Cloud infrastructure deployment and microservices orchestration.",
                confidence=0.99,
            ),
        ]

        pages = [
            PageManifest(
                page_number=1,
                classification="digital",
                width=612.0,
                height=792.0,
                character_count=250,
                element_count=4,
            )
        ]

        manifest = DocumentManifest(
            document_id=sample_doc_id,
            tenant_id="default_tenant",
            file_name="sample_invoice_2026.pdf",
            file_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            mime_type="application/pdf",
            file_size_bytes=1024,
            total_pages=1,
            pipeline_type=PipelineType.DIGITAL_PDF,
            pages=pages,
            elements=elements,
            artifacts=StorageArtifacts(
                raw_document_path="storage_data/raw/sample.pdf",
                manifest_path="storage_data/manifests/sample.json",
                extracted_json_path="storage_data/extracted/sample.json",
            ),
            quality_metrics=ExtractionQualityMetrics(
                total_characters=250,
                total_elements=4,
            ),
        )

        # Execute Agent 02 enrichment
        enriched = Agent02Interface.process_manifest(manifest)

        self.assertIsNotNone(enriched)
        self.assertEqual(enriched.document_id, sample_doc_id)
        self.assertEqual(enriched.status, "COMPLETED")
        self.assertEqual(enriched.classification.document_type, "INVOICE")
        self.assertEqual(enriched.classification.domain, "FINANCE")

        # Verify real extracted entities from sample text (no dummy values)
        entity_texts = [e.text for e in enriched.entities]
        self.assertTrue(any("INV-2026-999" in t for t in entity_texts), "Must extract real invoice number")
        self.assertTrue(any("Global Cloud Systems Pvt Ltd" in t or "Apex Data Corp" in t for t in entity_texts), "Must extract real organization")

        # Verify normalized values
        inv_entities = [e for e in enriched.entities if e.type.value == "INVOICE_NUMBER"]
        self.assertGreater(len(inv_entities), 0)
        self.assertEqual(inv_entities[0].normalized_value, "INV-2026-999")

        # Verify resolved entity clusters
        self.assertGreater(len(enriched.resolved_entities), 0)

        # Verify keywords & topics
        self.assertGreater(len(enriched.metadata.keywords), 0)
        self.assertGreater(len(enriched.metadata.topics), 0)

        # Verify quality scores
        self.assertEqual(enriched.quality.validation_status, "PASSED")
        self.assertGreaterEqual(enriched.quality.factual_consistency_score, 0.90)


if __name__ == "__main__":
    unittest.main()
