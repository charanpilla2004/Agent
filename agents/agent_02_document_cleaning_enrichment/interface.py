"""Agent 02: Document Cleaning & Enrichment Interface.
Subscribes to DocumentManifest output events from Agent 01 and executes
Intelligent Cleaning & Semantic Enrichment.
"""
from typing import Any, Optional
from agents.agent_02_document_cleaning_enrichment.app.repositories.document_repository import (
    DocumentRepository,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.document_schema import (
    Agent01IngestionInput,
    BoundingBoxInput,
    ElementInput,
    PageInput,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import (
    CleanedEnrichedDocument,
)
from agents.agent_02_document_cleaning_enrichment.app.services.enrichment_orchestrator import (
    EnrichmentOrchestrator,
)
from shared.schemas.manifest import DocumentManifest


class Agent02Interface:
    """Consumes canonical DocumentManifest from Agent 01 Ingestion and executes intelligent cleaning and enrichment."""

    _orchestrator = EnrichmentOrchestrator()

    @classmethod
    def process_manifest(cls, manifest: DocumentManifest) -> CleanedEnrichedDocument:
        """Transforms Agent 01 manifest into Agent 02 input, processes enrichment, and saves output."""
        elements_input = []
        for el in manifest.elements:
            bbox = None
            if el.bounding_box:
                bbox = BoundingBoxInput(
                    x0=el.bounding_box.x0,
                    y0=el.bounding_box.y0,
                    x1=el.bounding_box.x1,
                    y1=el.bounding_box.y1,
                )
            elements_input.append(
                ElementInput(
                    element_id=el.element_id,
                    page_number=el.page_number,
                    element_type=str(el.element_type.value if hasattr(el.element_type, "value") else el.element_type),
                    text=el.text or "",
                    confidence=el.confidence,
                    bounding_box=bbox,
                )
            )

        # Reconstruct pages from elements
        pages_dict: dict[int, list[str]] = {}
        for el in elements_input:
            pages_dict.setdefault(el.page_number, []).append(el.text)

        pages_input = []
        for p_num in sorted(pages_dict.keys()):
            els = [t for t in pages_dict[p_num] if t]
            # When OCR outputs single words per element, join with space; if lines/paragraphs, join with \n
            is_word_level = len(els) > 5 and sum(len(w.split()) == 1 for w in els) / len(els) > 0.7
            sep = " " if is_word_level else "\n"
            pages_input.append(
                PageInput(
                    page_number=p_num,
                    text=sep.join(els),
                    elements=[e for e in elements_input if e.page_number == p_num],
                )
            )

        ingestion_input = Agent01IngestionInput(
            document_id=manifest.document_id,
            tenant_id=manifest.tenant_id,
            file_name=manifest.file_name,
            file_hash=manifest.file_hash,
            mime_type=manifest.mime_type,
            total_pages=manifest.total_pages,
            raw_storage_path=getattr(manifest, "raw_storage_path", None) or (manifest.artifacts.raw_document_path if hasattr(manifest, "artifacts") and manifest.artifacts else None),
            manifest_storage_path=getattr(manifest, "manifest_storage_path", None) or (manifest.artifacts.manifest_path if hasattr(manifest, "artifacts") and manifest.artifacts else None),
            elements=elements_input,
            pages=pages_input,
        )

        enriched_doc = cls._orchestrator.process(ingestion_input)
        DocumentRepository.save_enriched_document(enriched_doc)
        return enriched_doc

    @classmethod
    def handle_document_ingestion_completed(cls, event_payload: dict[str, Any]) -> dict[str, Any]:
        """Event bus handler invoked when Agent 01 finishes ingestion."""
        doc_id = event_payload.get("document_id")
        tenant_id = event_payload.get("tenant_id", "default_tenant")
        manifest_data = event_payload.get("manifest")

        if manifest_data:
            manifest = DocumentManifest.model_validate(manifest_data)
            enriched = cls.process_manifest(manifest)
            return {
                "status": "success",
                "document_id": doc_id,
                "enrichment_status": enriched.status,
                "entities_count": len(enriched.entities),
            }

        return {
            "status": "ignored",
            "document_id": doc_id,
            "message": "No manifest provided in event payload",
        }

    @classmethod
    def get_enriched_document(cls, document_id: str, tenant_id: str = "default_tenant") -> Optional[CleanedEnrichedDocument]:
        """Retrieves stored enriched document contract."""
        return DocumentRepository().get_by_id(document_id, tenant_id=tenant_id)
