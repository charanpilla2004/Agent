"""Master orchestrator executing the 9-stage Agent 03 chunking architecture."""
import time
from typing import Optional, Union
from backend.monitoring.tracing import trace_agent
from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import CleanedEnrichedDocument
from agents.agent_03_intelligent_chunking.app.core.contextualizer import ContextualizationProcessor
from agents.agent_03_intelligent_chunking.app.core.metadata_tracker import MetadataSourceTracker
from agents.agent_03_intelligent_chunking.app.core.parent_child_generator import ParentChildChunkGenerator
from agents.agent_03_intelligent_chunking.app.core.strategy_router import ChunkingStrategyRouter
from agents.agent_03_intelligent_chunking.app.core.structure_analyzer import DocumentStructureAnalyzer
from agents.agent_03_intelligent_chunking.app.core.validation_engine import ChunkValidationEngine
from agents.agent_03_intelligent_chunking.app.repositories.chunk_repository import ChunkRepository
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import (
    Chunk,
    ChunkMetadata,
    ChunkType,
    ChunkingStrategy,
    ParentChildMapping,
)
from agents.agent_03_intelligent_chunking.app.schemas.output_schema import ChunkRegistryManifest


class ChunkingOrchestrator:
    """Executes the full 9-step intelligent chunking and parent-child hierarchy pipeline."""

    def __init__(
        self,
        default_chunk_size: int = 800,
        default_overlap: int = 100,
        enable_parent_child: bool = True,
    ):
        self.router = ChunkingStrategyRouter(default_chunk_size=default_chunk_size, default_overlap=default_overlap)
        self.parent_child_gen = ParentChildChunkGenerator(
            parent_chunk_size=1600,
            parent_overlap=200,
            child_chunk_size=400,
            child_overlap=50
        )
        self.validator = ChunkValidationEngine(min_chunk_chars=15)
        self.repository = ChunkRepository()
        self.enable_parent_child = enable_parent_child

    @trace_agent(name="Agent_03_IntelligentChunking", run_type="chain", tags=["agent-03", "chunking"])
    def process(self, enriched_doc: Union[CleanedEnrichedDocument, dict]) -> ChunkRegistryManifest:
        """Consumes CleanedEnrichedDocument from Agent 02 and emits ChunkRegistryManifest."""
        start_time = time.perf_counter()

        if isinstance(enriched_doc, dict):
            enriched_doc = CleanedEnrichedDocument.model_validate(enriched_doc)

        doc_id = enriched_doc.document_id
        tenant_id = enriched_doc.tenant_id
        full_text = enriched_doc.cleaned_content.text
        pages = enriched_doc.cleaned_content.pages
        classification = enriched_doc.classification
        domain_str = classification.domain.value if hasattr(classification.domain, "value") else str(classification.domain)
        doc_type_str = classification.document_type.value if hasattr(classification.document_type, "value") else str(classification.document_type)

        doc_title = (getattr(enriched_doc.metadata, "title", None) if enriched_doc.metadata else None) or f"Document_{doc_id[:8]}"
        entities_data = [e.model_dump() if hasattr(e, "model_dump") else e for e in enriched_doc.entities]
        keywords_data = enriched_doc.keywords or []

        # -------------------------------------------------------------
        # STAGE 1: DOCUMENT STRUCTURE ANALYZER
        # -------------------------------------------------------------
        pages_dict = [{"page_number": p.page_number, "text": p.text} for p in pages] if pages else []
        structure = DocumentStructureAnalyzer.analyze_structure(
            text=full_text,
            document_title=doc_title,
            pages_text=pages_dict
        )

        # -------------------------------------------------------------
        # STAGE 2 & 3: CONTENT CLASSIFIER & STRATEGY ROUTER
        # -------------------------------------------------------------
        all_parent_chunks: list[Chunk] = []
        all_child_chunks: list[Chunk] = []
        all_mappings: list[ParentChildMapping] = []
        strategy_counts: dict[str, int] = {}

        for section in structure.sections:
            sec_text = section.content.strip()
            if not sec_text:
                continue

            chunks_raw, decision = self.router.route_and_chunk(
                text=sec_text,
                section_path=section.section_path
            )

            strat_name = decision.selected_strategy.value
            strategy_counts[strat_name] = strategy_counts.get(strat_name, 0) + len(chunks_raw)

            # ---------------------------------------------------------
            # STAGE 4: PARENT-CHILD CHUNK GENERATOR
            # ---------------------------------------------------------
            if self.enable_parent_child:
                parents, children, maps = self.parent_child_gen.generate_hierarchy(
                    text=sec_text,
                    document_id=doc_id,
                    tenant_id=tenant_id,
                    page_number=section.page_number,
                    section_path=section.section_path,
                    strategy=decision.selected_strategy,
                    content_type=decision.content_type.value,
                    start_parent_idx=len(all_parent_chunks) + 1,
                    start_child_idx=len(all_child_chunks) + 1,
                )
                all_parent_chunks.extend(parents)
                all_child_chunks.extend(children)
                all_mappings.extend(maps)
            else:
                # Flat chunks without parent-child nesting
                for idx, c_text in enumerate(chunks_raw):
                    chk_id = MetadataSourceTracker.generate_chunk_id(doc_id, section.page_number, idx + 1)
                    flat_chunk = Chunk(
                        chunk_id=chk_id,
                        parent_chunk_id=None,
                        chunk_type=ChunkType.STANDARD,
                        chunk_index=idx + 1,
                        content=c_text,
                        contextualized_content=c_text,
                        metadata=ChunkMetadata(
                            document_id=doc_id,
                            tenant_id=tenant_id,
                            page_number=section.page_number,
                            section_path=section.section_path,
                            strategy=decision.selected_strategy,
                            content_type=decision.content_type.value
                        )
                    )
                    all_child_chunks.append(flat_chunk)

        # -------------------------------------------------------------
        # STAGE 5: CONTEXTUALIZATION PROCESSOR
        # -------------------------------------------------------------
        ContextualizationProcessor.contextualize_all(
            all_parent_chunks,
            document_title=doc_title,
            domain=domain_str,
            document_type=doc_type_str,
            tenant_id=tenant_id
        )
        ContextualizationProcessor.contextualize_all(
            all_child_chunks,
            document_title=doc_title,
            domain=domain_str,
            document_type=doc_type_str,
            tenant_id=tenant_id
        )

        # -------------------------------------------------------------
        # STAGE 7: METADATA & SOURCE TRACKING
        # -------------------------------------------------------------
        for c in all_parent_chunks:
            MetadataSourceTracker.enrich_chunk_metadata(c, available_entities=entities_data, available_keywords=keywords_data)
        for c in all_child_chunks:
            MetadataSourceTracker.enrich_chunk_metadata(c, available_entities=entities_data, available_keywords=keywords_data)

        # -------------------------------------------------------------
        # STAGE 8: CHUNK VALIDATION ENGINE
        # -------------------------------------------------------------
        all_eval_chunks = all_parent_chunks + all_child_chunks
        validated_chunks, scorecard = self.validator.validate_chunks(
            chunks=all_eval_chunks,
            parent_chunks=all_parent_chunks,
            mappings=all_mappings
        )

        # Separate validated parents and children
        val_parents = [c for c in validated_chunks if c.chunk_type == ChunkType.PARENT]
        val_children = [c for c in validated_chunks if c.chunk_type != ChunkType.PARENT]

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

        # -------------------------------------------------------------
        # STAGE 9: CHUNK REGISTRY & STORAGE
        # -------------------------------------------------------------
        manifest = ChunkRegistryManifest(
            document_id=doc_id,
            tenant_id=tenant_id,
            status="COMPLETED",
            contract_version="1.0.0",
            total_parent_chunks=len(val_parents),
            total_child_chunks=len(val_children),
            total_chunks=len(validated_chunks),
            parent_chunks=val_parents,
            child_chunks=val_children,
            chunks=validated_chunks,
            parent_child_map=all_mappings,
            strategy_distribution=strategy_counts,
            quality=scorecard,
            processing_duration_ms=duration_ms
        )

        self.repository.save(manifest)
        return manifest

