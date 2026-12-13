"""UI routes serving interactive dashboard and multi-agent topology views."""
from pathlib import Path
from fastapi import APIRouter, Request, status
from fastapi.responses import HTMLResponse, JSONResponse

router = APIRouter(tags=["UI & Dashboard"])

UI_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"
HTML_FILE = UI_DIR / "index.html"
FALLBACK_HTML_FILE = Path(__file__).resolve().parent.parent / "ui" / "index.html"


@router.get("/ui", response_class=HTMLResponse, summary="Interactive Ingestion & Orchestration Dashboard")
async def get_dashboard_ui():
    """Serves the single-page application dashboard for document ingestion & orchestration."""
    target_file = HTML_FILE if HTML_FILE.exists() else FALLBACK_HTML_FILE
    if target_file.exists():
        content = target_file.read_text(encoding="utf-8")
        return HTMLResponse(
            content=content,
            status_code=status.HTTP_200_OK,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return HTMLResponse(
        content="<h1>UI Dashboard template not found</h1>",
        status_code=status.HTTP_404_NOT_FOUND,
    )


@router.get("/api/v1/orchestration/topology", summary="Multi-Agent Ecosystem Topology & Status")
async def get_orchestration_topology():
    """Returns real-time status and telemetry of all agents in the multi-agent RAG system."""
    return {
        "ecosystem": "Multi-Agent RAG Platform",
        "version": "1.0.0",
        "agents": [
            {
                "id": "agent_01_document_ingestion",
                "name": "Agent 01: Document Ingestion",
                "status": "active",
                "role": "Multimodal Ingestion, Layout Preservation & Manifest Assembly",
                "engines": ["Docling", "PaddleOCR", "pdfplumber", "python-docx"],
                "output_contract": "DocumentManifest (v1.0.0)",
            },
            {
                "id": "agent_02_document_cleaning_enrichment",
                "name": "Agent 02: Document Cleaning & Enrichment",
                "status": "active",
                "is_locked": False,
                "role": "NLP Preprocessing, Boilerplate Stripping, NER, Taxonomy Classification & Semantic Enrichment",
                "event_trigger": "document.ingestion.completed",
                "output_contract": "CleanedEnrichedDocument (v1.0.0)",
            },
            {
                "id": "agent_03_intelligent_chunking",
                "name": "Agent 03: Intelligent Chunking & Chunk Management",
                "status": "active",
                "is_locked": False,
                "role": "9-Stage Dynamic Strategy Routing, Parent-Child Dual Hierarchy & Chunk Registry",
                "output_contract": "ChunkRegistryManifest (v1.0.0)",
            },
            {
                "id": "agent_04_indexing_embedding",
                "name": "Agent 04: Vector Indexing & Hybrid Search",
                "status": "active",
                "is_locked": False,
                "role": "12-Step Dense Embedding Generation, BM25 Sparse Indexing & ChromaDB Upsertion",
                "target_stores": ["ChromaDB", "SQLite Audit Mirror"],
                "output_contract": "VectorIndexManifest (v1.0.0)",
            },
            {
                "id": "agent_05_query_intake_validation",
                "track": "query",
                "name": "Agent 05: Query Intake and Validation Agent",
                "status": "active",
                "is_locked": False,
                "role": "12-Stage Deterministic Intake, JWT Auth, Ownership/ACL, Normalization, Language Detection, Rate Limiting & Dispatch",
                "output_contract": "ValidatedQuery (v1.0.0)",
            },
            {
                "id": "agent_06_query_intent_routing",
                "track": "query",
                "name": "Agent 06: Query Intent Classification, Routing, Decomposition & RAG-Fusion Agent",
                "status": "active",
                "is_locked": False,
                "role": "Hybrid Intent/Domain Classification, Complexity Scoring, Query Decomposition, RAG-Fusion Planning, KB & Tool Routing (LangGraph)",
                "engines": ["LangGraph", "Rule+LLM Hybrid", "MetadataRegistry", "RAG-Fusion Planner"],
                "output_contract": "Agent6Response (v1.0.0)",
            },
            {
                "id": "agent_07_query_transformation_decomposition",
                "track": "query",
                "name": "Agent 7: Query Transformation and Decomposition Agent",
                "status": "active",
                "is_locked": False,
                "role": "Query Rewriting, Expansion, Multi-Query RAG Fusion Prep, HyDE, Decomposition, Multi-Hop DAG & Budget Governance",
                "engines": ["Constraint Validator", "DenseEmbedder HyDE", "NetworkX Multi-Hop DAG"],
                "output_contract": "Agent7Response (v1.0.0)",
            },
            {
                "id": "agent_08_dense_retrieval",
                "track": "query",
                "name": "Agent 08: Dense Retrieval Agent",
                "status": "active",
                "is_locked": False,
                "role": "Stage 4 of Query Understanding & Retrieval (Semantic ChromaDB Vector Search, Tenant/ACL Filters & Parent-Child Expansion)",
                "endpoint": "/api/v1/agents/agent-08/retrieve",
            },
            {
                "id": "agent_09_sparse_retrieval",
                "track": "query",
                "name": "Agent 09: Sparse Retrieval Agent",
                "status": "active",
                "is_locked": False,
                "role": "Stage 5 of Query Understanding & Retrieval (Okapi BM25, Exact Identifiers/Clauses, Positional Phrase/Proximity & Lexical Filters)",
                "endpoint": "/api/v1/agents/agent-09/retrieve",
            },
            {
                "id": "agent_10_hybrid_retrieval_fusion",
                "track": "query",
                "name": "Agent 10: Hybrid Retrieval and Fusion Agent",
                "status": "active",
                "is_locked": False,
                "role": "Stage 6 of Query Understanding & Retrieval (Weighted RRF, Multi-Query Fusion, Subquestion Quotas & Provenance)",
                "endpoint": "/api/v1/agent-10/fusion",
            },
            {
                "id": "agent_11_cross_encoder_reranking",
                "track": "query",
                "name": "Agent 11: Cross-Encoder Reranking Agent",
                "status": "active",
                "is_locked": False,
                "role": "Stage 7 of Query Understanding & Retrieval (PyTorch Cross-Encoder Reranking, Calibrated Thresholds & Degraded Fallback)",
                "endpoint": "/api/v1/agent-11/rerank",
            },
            {
                "id": "agent_12_evidence_evaluation_adaptive",
                "track": "query",
                "name": "Agent 12: Evidence Evaluation and Adaptive Retrieval Agent",
                "status": "active",
                "is_locked": False,
                "role": "CRAG & Self-RAG Evidence Sufficiency, Contradiction Resolution, Authority/Freshness Gate & Bounded Adaptive Retry",
                "endpoint": "/api/v1/agent-12/evaluate",
                "stages": 9,
            },
            {
                "id": "agent_13_context_engineering_assembly",
                "track": "context_generation",
                "section": "Context engineering and answer generation",
                "name": "Agent 13: Context Engineering and Assembly Agent",
                "status": "active",
                "is_locked": False,
                "role": "Parent-Child & Neighbor Expansion, MinHash/LSH Deduplication, Exception/Conflict Protection, MMR, Model Budgeting, Compression, Propositions, RAPTOR & Citations",
                "endpoint": "/api/v1/agent-13/context/assemble",
                "output_contract": "Agent13ContextPackage (v1.0)",
                "stages": 19,
            },
            {
                "id": "agent_14_grounded_answer_generation",
                "track": "context_generation",
                "section": "Context engineering and answer generation",
                "name": "Agent 14: Grounded Answer Generation Agent",
                "status": "active",
                "is_locked": False,
                "role": "Multi-Provider Grounded Synthesis, Claim-Level Entailment/Numerical Checks, Citations & SSE Streaming",
                "endpoint": "/api/v1/agent14/generate",
                "output_contract": "Agent14GenerateResponse (v1.0.0)",
                "stages": 8,
            },
            {
                "id": "agent_15_claim_verification",
                "track": "context_generation",
                "section": "Context engineering and answer generation",
                "name": "Agent 15: Claim and Citation Verification Agent",
                "status": "active",
                "is_locked": False,
                "role": "Atomic Claim Verification, NLI Entailment, Numerical/Date Checks, Exception Omission & Citation Auditing",
                "endpoint": "/api/v1/verification/verify",
                "output_contract": "Agent15VerificationReport (v1.0.0)",
                "stages": 8,
            },
        ],
    }

