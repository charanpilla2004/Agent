"""Master orchestrator executing the 10-step cleaning and enrichment pipeline."""
import time
from typing import Any
from agents.agent_02_document_cleaning_enrichment.app.core.confidence_scorer import (
    ConfidenceScorer,
)
from agents.agent_02_document_cleaning_enrichment.app.core.metadata_builder import (
    MetadataBuilder,
)
from agents.agent_02_document_cleaning_enrichment.app.core.quality_validator import (
    QualityValidator,
)
from agents.agent_02_document_cleaning_enrichment.app.core.summarizer import (
    DocumentSummarizer,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.document_schema import (
    Agent01IngestionInput,
    PageInput,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import (
    CleanedContent,
    CleanedEnrichedDocument,
    CleanedPage,
)
from agents.agent_02_document_cleaning_enrichment.app.services.cleaning_service import (
    CleaningService,
)
from agents.agent_02_document_cleaning_enrichment.app.services.classification_service import (
    ClassificationService,
)
from agents.agent_02_document_cleaning_enrichment.app.services.enrichment_service import (
    EnrichmentService,
)
from agents.agent_02_document_cleaning_enrichment.app.services.llm_enrichment_service import (
    LLMEnrichmentService,
)
from backend.monitoring.tracing import trace_agent


class EnrichmentOrchestrator:
    """Coordinates end-to-end execution of Document Cleaning & Enrichment."""

    def __init__(self):
        self._enrichment_service = EnrichmentService()

    @trace_agent(name="Agent_02_DocumentCleaning_Enrichment", run_type="chain", tags=["agent-02", "enrichment"])
    def process(self, input_data: Agent01IngestionInput) -> CleanedEnrichedDocument:
        """Executes the full Agent 02 pipeline on validated ingestion input."""
        start_time = time.time()

        # 1. Prepare raw pages
        pages = input_data.pages
        if not pages:
            raw_text = ""
            if input_data.elements:
                raw_text = "\n\n".join(e.text for e in input_data.elements if e.text)
            pages = [PageInput(page_number=1, text=raw_text or "")]

        raw_original_text = "\n\n".join(p.text for p in pages)
        pages_dict = [{"page_number": p.page_number, "text": p.text} for p in pages]

        # 2. Text Normalization, Noise Removal, and Header/Footer Stripping
        cleaned_pages, boilerplate = CleaningService.clean_document_pages(pages_dict)
        cleaned_full_text = "\n\n".join(p.text for p in cleaned_pages if p.text.strip())

        # 3. Document Classification & Domain Detection
        classification = ClassificationService.classify_document(cleaned_full_text)

        # 4. Semantic Enrichment (NER, Resolution, Relationships, Keywords, Topics, PII)
        enrichment_data = self._enrichment_service.enrich_document(
            pages=[{"page_number": p.page_number, "text": p.text} for p in cleaned_pages],
            full_text=cleaned_full_text,
        )

        entities = enrichment_data["entities"]
        resolved_entities = enrichment_data["resolved_entities"]
        relationships = enrichment_data["relationships"]
        keywords = enrichment_data["keywords"]
        topics = enrichment_data["topics"]
        pii = enrichment_data["pii"]

        # 5. Contextual LLM Relationship Extraction
        llm_relations = LLMEnrichmentService.enrich_relationships(
            cleaned_full_text, classification, entities
        )
        for rel in llm_relations:
            if not any(r.subject == rel.subject and r.predicate == rel.predicate for r in relationships):
                relationships.append(rel)

        # 6. Summary Extraction: Extractive Baseline with optional LLM summary
        summary = DocumentSummarizer.summarize(
            text=cleaned_full_text,
            max_sentences=3,
            pages_text=[p.text for p in cleaned_pages],
        )

        # 7. Quality Validation & Factual Consistency Audit
        quality = QualityValidator.validate(
            original_text=raw_original_text,
            cleaned_text=cleaned_full_text,
            classification=classification,
            entities=entities,
            relationships=relationships,
            summary=summary,
        )

        duration_ms = round((time.time() - start_time) * 1000, 2)

        # 8. Assemble final canonical contract
        return MetadataBuilder.build_document(
            document_id=input_data.document_id,
            tenant_id=input_data.tenant_id,
            cleaned_pages=cleaned_pages,
            classification=classification,
            entities=entities,
            resolved_entities=resolved_entities,
            keywords=keywords,
            topics=topics,
            summary=summary,
            quality=quality,
            relationships=relationships,
            pii=pii,
            processing_duration_ms=duration_ms,
        )

