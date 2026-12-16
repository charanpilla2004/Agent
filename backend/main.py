"""Unified FastAPI Backend Application connecting Frontend, Database, and Multi-Agent Services."""
from contextlib import asynccontextmanager
import inspect
from pathlib import Path
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from backend.api.admin_routes import router as admin_router
from backend.api.auth_routes import router as auth_router
from backend.api.chat_routes import router as chat_router
from backend.api.document_routes import router as document_router
from backend.api.health_routes import router as health_router
from backend.api.processing_routes import router as processing_router
from backend.api.ui_routes import router as ui_router
from backend.api.upload_routes import router as upload_router
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.api.routes.cleaning_routes import (
    router as cleaning_router,
)
from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.api.routes.enrichment_routes import (
    router as enrichment_router,
)
from agents.agent_03_intelligent_chunking.app.api.routes.chunking_routes import (
    router as chunking_router,
)
from agents.agent_04_indexing_embedding.app.api.routes.indexing_routes import (
    router as indexing_router,
)
from agents.agent_05_query_intake_validation.app.api.chat_routes import (
    conversations_router as agent05_conversations_router,
    router as agent05_chat_router,
)
from agents.agent_05_query_intake_validation.app.api.health_routes import (
    router as agent05_health_router,
)
from agents.agent_06_query_intent_routing.app.api.routes import (
    router as agent06_router,
)
from agents.agent_07_query_transformation_decomposition.app.api.routes.health import (
    router as agent07_health_router,
)
from agents.agent_07_query_transformation_decomposition.app.api.routes.transformation import (
    router as agent07_router,
)
from agents.agent_08_dense_retrieval.app.api.routes.health import (
    router as agent08_health_router,
)
from agents.agent_08_dense_retrieval.app.api.routes.retrieval import (
    router as agent08_retrieval_router,
)
from agents.agent_09_sparse_retrieval.app.api.routes.sparse_routes import (
    router as agent09_sparse_router,
)
from agents.agent_10_hybrid_retrieval_fusion.app.api.routes.fusion_routes import (
    router as agent10_fusion_router,
)
from agents.agent_10_hybrid_retrieval_fusion.app.api.routes.health_routes import (
    router as agent10_health_router,
)
from agents.agent_11_cross_encoder_reranking.app.api.routes import (
    router as agent11_rerank_router,
)
from agents.agent_11_cross_encoder_reranking.app.api.health import (
    router as agent11_health_router,
)
from agents.agent_12_evidence_evaluation_adaptive.app.api.routes import (
    router as agent12_eval_router,
)
from agents.agent_12_evidence_evaluation_adaptive.app.api.health import (
    router as agent12_health_router,
)
from agents.agent_13_context_engineering_assembly.app.api.routes import (
    router as agent13_context_router,
)
from agents.agent_13_context_engineering_assembly.app.api.health import (
    router as agent13_health_router,
)
from agents.agent_14_grounded_answer_generation.app.api.routes import (
    router as agent14_router,
)
from agents.agent_15_claim_verification.app.api.routes.verification import (
    router as agent15_verification_router,
)
from agents.agent_15_claim_verification.app.api.routes.health import (
    gateway_health_router as agent15_health_router,
)
from agents.agent_05_query_intake_validation.app.main import (
    register_agent05_exception_handler,
)
from agents.agent_05_query_intake_validation.app.middleware.request_context import (
    RequestContextMiddleware,
)
from backend.config import settings
from backend.monitoring.logger import logger
from backend.monitoring.tracing import set_correlation_id
from database.connection import async_engine, sync_engine
from database.migrations import ensure_memory_schema
from database.models import Base
from database.repositories.user_repository import UserRepository
from shared.common.errors import RAGException

# Path to separate Frontend directory
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
INDEX_HTML = FRONTEND_DIR / "index.html"
LOGIN_HTML = FRONTEND_DIR / "login.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle startup and shutdown hooks."""
    logger.info("Initializing Multi-Agent RAG Backend Gateway (%s)...", settings.APP_VERSION)
    
    # Ensure physical storage paths exist
    _ = settings.uploads_path
    _ = settings.extracted_path
    _ = settings.images_path
    _ = settings.temp_path

    # Initialize relational database schemas and default tenant accounts
    try:
        ensure_memory_schema(sync_engine)
        logger.info("Relational database schemas initialized successfully.")
        from sqlalchemy.orm import Session
        with Session(sync_engine) as session:
            UserRepository(session).seed_default_users()
        logger.info("Default multi-tenant authentication accounts seeded successfully.")
    except Exception as e:
        logger.warning("Database schema auto-creation or user seed skipped: %s", e)

    yield

    logger.info("Shutting down Multi-Agent RAG Backend Gateway.")
    if hasattr(async_engine, "dispose"):
        res = async_engine.dispose()
        if inspect.isawaitable(res):
            await res


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
### 🌐 Interactive Web Applications:
- 👉 **[Launch Main Agent Chat & Ingestion Dashboard](/ui)**
- 🔐 **[Launch Login & Signup Portal](/login)**

Clean, unified backend gateway connecting the Frontend, Database, and Multi-Agent Systems.
""",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS Middleware
app.add_middleware(RequestContextMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):
    """Injects correlation ID and enforces no-cache headers for UI and JS assets."""
    cid = request.headers.get("X-Correlation-ID")
    cid = set_correlation_id(cid)
    response = await call_next(request)
    response.headers["X-Correlation-ID"] = cid
    if request.url.path.startswith("/static") or request.url.path in ("/", "/ui", "/login"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# Global Exception Handler
register_agent05_exception_handler(app)


@app.exception_handler(RAGException)
async def rag_exception_handler(request: Request, exc: RAGException):
    logger.warning("Handled RAG domain exception: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": exc.__class__.__name__, "message": exc.message, "details": exc.details},
    )


# Register API Routers
app.include_router(health_router)
app.include_router(ui_router)
app.include_router(auth_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/v1")
app.include_router(upload_router, prefix="/api/v1")
app.include_router(document_router, prefix="/api/v1")
app.include_router(processing_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(cleaning_router, prefix="/api/v1")
app.include_router(enrichment_router, prefix="/api/v1")
app.include_router(chunking_router, prefix="/api/v1")
app.include_router(indexing_router, prefix="/api/v1")
app.include_router(agent05_chat_router, prefix="/api/v1")
app.include_router(agent05_conversations_router, prefix="/api/v1")
app.include_router(agent05_health_router, prefix="/api/v1")
app.include_router(agent06_router, prefix="/api/v1")
app.include_router(agent07_router, prefix="/api/v1")
app.include_router(agent07_health_router, prefix="/api/v1")
app.include_router(agent08_retrieval_router, prefix="/api/v1")
app.include_router(agent08_health_router, prefix="/api/v1")
app.include_router(agent09_sparse_router, prefix="/api/v1/agents/agent-09")
app.include_router(agent10_fusion_router, prefix="/api/v1")
app.include_router(agent10_health_router, prefix="/api/v1")
app.include_router(agent11_rerank_router, prefix="/api/v1")
app.include_router(agent11_health_router, prefix="/api/v1")
app.include_router(agent12_eval_router, prefix="/api/v1")
app.include_router(agent12_health_router, prefix="/api/v1")
app.include_router(agent13_context_router, prefix="/api/v1")
app.include_router(agent13_health_router, prefix="/api/v1")
app.include_router(agent14_router, prefix="/api/v1")
app.include_router(agent15_health_router, prefix="/api/v1")
app.include_router(agent15_verification_router, prefix="/api/v1")

from fastapi.staticfiles import StaticFiles

class NoCacheStaticFiles(StaticFiles):
    """Enforces zero-caching across all static frontend CSS, JS, and module files."""
    def is_not_modified(self, response_headers, request_headers) -> bool:
        return False

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response

# Mount static files to serve modular CSS, JS, and component assets
app.mount("/static", NoCacheStaticFiles(directory=str(FRONTEND_DIR)), name="static")


# Serve Frontend Views directly from the `frontend/` directory
@app.get("/", response_class=HTMLResponse, summary="Interactive UI Dashboard Root")
async def root():
    """Serves the interactive UI dashboard at the root URL."""
    if INDEX_HTML.exists():
        return HTMLResponse(
            content=INDEX_HTML.read_text(encoding="utf-8"),
            status_code=status.HTTP_200_OK,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return HTMLResponse(content="<h1>Frontend index.html not found</h1>", status_code=status.HTTP_404_NOT_FOUND)


@app.get("/login", response_class=HTMLResponse, summary="User Authentication & Login Portal")
async def login_portal():
    """Serves the user login page."""
    if LOGIN_HTML.exists():
        return HTMLResponse(
            content=LOGIN_HTML.read_text(encoding="utf-8"),
            status_code=status.HTTP_200_OK,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return HTMLResponse(content="<h1>Frontend login.html not found</h1>", status_code=status.HTTP_404_NOT_FOUND)


@app.get("/signup", response_class=HTMLResponse, summary="User Registration Portal")
async def signup_portal():
    """Serves the signup registration page."""
    if LOGIN_HTML.exists():
        return HTMLResponse(
            content=LOGIN_HTML.read_text(encoding="utf-8"),
            status_code=status.HTTP_200_OK,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return HTMLResponse(content="<h1>Frontend login.html not found</h1>", status_code=status.HTTP_404_NOT_FOUND)


@app.get("/api/v1/info", summary="Service Metadata")
async def service_info():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "online",
        "frontend": "/ui",
        "docs": "/docs",
        "database": "SQLite (ingestion.db)",
        "agents": [
            "agent_01_document_ingestion",
            "agent_02_document_cleaning_enrichment",
            "agent_03_intelligent_chunking",
            "agent_04_indexing_embedding",
            "agent_05_query_intake_validation",
            "agent_06_query_intent_routing",
            "agent_07_query_transformation_decomposition",
            "agent_08_dense_retrieval",
            "agent_09_sparse_retrieval",
            "agent_10_hybrid_retrieval_fusion",
            "agent_11_cross_encoder_reranking",
            "agent_12_evidence_evaluation_adaptive",
            "agent_13_context_engineering_assembly",
            "agent_14_grounded_answer_generation",
            "agent_15_claim_verification",
        ],
    }

