"""Tests for metadata synthesis, keywords, topics, and summarization."""
import unittest
from agents.agent_02_document_cleaning_enrichment.app.core.keyword_extractor import KeywordExtractor
from agents.agent_02_document_cleaning_enrichment.app.core.metadata_builder import MetadataBuilder
from agents.agent_02_document_cleaning_enrichment.app.core.summarizer import DocumentSummarizer
from agents.agent_02_document_cleaning_enrichment.app.core.topic_extractor import TopicExtractor
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    DocumentClassification,
    DocumentQualityMetrics,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import CleanedPage


class TestMetadata(unittest.TestCase):
    def test_keyword_and_topic_extraction(self):
        text = (
            "Cloud architecture microservices deployment with Kubernetes and API gateways. "
            "High throughput and low latency database caching systems."
        )
        keywords = KeywordExtractor.extract_keywords(text, max_keywords=5)
        self.assertGreater(len(keywords), 0)

        topics = TopicExtractor.extract_topics(text, max_topics=3)
        self.assertIn("Software & Engineering Architecture", topics)

    def test_summarization(self):
        text = (
            "Acme Corp announced record revenue for Q3 2026. "
            "Net income rose 35 percent year over year. "
            "Operating expenses decreased significantly due to automation. "
            "The company expects continued momentum into the upcoming fiscal year."
        )
        summary = DocumentSummarizer.summarize(text, max_sentences=2)
        self.assertTrue(len(summary) > 20)

    def test_metadata_builder(self):
        pages = [CleanedPage(page_number=1, text="Cleaned text content", char_count=20, word_count=3)]
        cls_meta = DocumentClassification(
            document_type="GENERAL", domain="GENERAL", confidence=0.9, language="en", language_confidence=0.98
        )
        quality = DocumentQualityMetrics()
        doc = MetadataBuilder.build_document(
            document_id="doc_123",
            tenant_id="default_tenant",
            cleaned_pages=pages,
            classification=cls_meta,
            entities=[],
            resolved_entities=[],
            keywords=["content", "text"],
            topics=["General"],
            summary="Cleaned text content summary.",
            quality=quality,
        )
        self.assertEqual(doc.document_id, "doc_123")
        self.assertEqual(doc.status, "COMPLETED")
        self.assertEqual(doc.cleaned_content.word_count, 3)


if __name__ == "__main__":
    unittest.main()

