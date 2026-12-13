"""UI routes serving interactive dashboard and multi-agent topology views."""
from pathlib import Path
from fastapi import APIRouter, Request, status
from fastapi.responses import HTMLResponse, JSONResponse

router = APIRouter(tags=["UI & Dashboard"])

UI_DIR = Path(__file__).resolve().parents[5] / "frontend"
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
                "is_locked": False,
            },
            {
                "id": "agent_02_document_cleaning_enrichment",
                "name": "Agent 02: Document Cleaning & Enrichment",
                "status": "active",
                "role": "NLP Preprocessing, Boilerplate Stripping, NER, Taxonomy Classification & Semantic Enrichment",
                "event_trigger": "document.ingestion.completed",
                "output_contract": "CleanedEnrichedDocument (v1.0.0)",
                "is_locked": False,
            },
            {
                "id": "agent_03_intelligent_chunking",
                "name": "Agent 03: Intelligent Chunking & Chunk Management",
                "status": "active",
                "role": "Production Multi-Strategy Chunking, Parent-Child Hierarchy & Contextual Registry",
                "event_trigger": "document.enrichment.completed",
                "output_contract": "ChunkRegistryManifest (v1.0.0)",
                "is_locked": False,
            },
            {
                "id": "agent_04_indexing_embedding",
                "name": "Agent 04: Vector Indexing & Hybrid Search",
                "status": "locked",
                "role": "Dense & Sparse Vector Indexing",
                "target_stores": ["Qdrant", "Milvus", "PGVector"],
                "is_locked": True,
            },
            {
                "id": "agent_05_query_routing",
                "name": "Agent 05: Query Routing & Decomposition",
                "status": "locked",
                "role": "Intent Classification, Multi-Query Expansion",
                "is_locked": True,
            },
            {
                "id": "agent_06_retrieval_reranking",
                "name": "Agent 06: Retrieval & Re-Ranking",
                "status": "locked",
                "role": "Cross-Encoder Neural Re-Ranking, Reciprocal Rank Fusion",
                "is_locked": True,
            },
            {
                "id": "agent_07_synthesis_evaluation",
                "name": "Agent 07: Grounded Synthesis & Evaluation",
                "status": "locked",
                "role": "Grounded Response Generation with Citations & Hallucination Checks",
                "is_locked": True,
            },
        ],
    }

