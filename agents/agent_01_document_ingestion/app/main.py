"""Main FastAPI Application Entrypoint for Agent 01 Document Ingestion Service."""
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from multi_agent_rag.services.agent_01_document_ingestion.app.api.auth_routes import (
    router as auth_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.api.chat_routes import (
    router as chat_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.api.document_routes import (
    router as document_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.api.health_routes import (
    router as health_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.api.processing_routes import (
    router as processing_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.api.ui_routes import (
    router as ui_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.api.upload_routes import (
    router as upload_router,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.config import settings
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import (
    correlation_id_ctx,
    logger,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.tracing import (
    set_correlation_id,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import (
    Base,
    async_engine,
    sync_engine,
)
from multi_agent_rag.shared.common.errors import RAGException


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle startup and shutdown hooks."""
    logger.info("Initializing Agent 01 Document Ingestion Service (%s)...", settings.APP_VERSION)
    # Ensure storage paths exist
    _ = settings.uploads_path
    _ = settings.extracted_path
    _ = settings.images_path
    _ = settings.temp_path

    # Initialize tables if configured
    try:
        Base.metadata.create_all(bind=sync_engine)
        logger.info("Relational database schemas initialized successfully.")
        from sqlalchemy.orm import Session
        from multi_agent_rag.services.agent_01_document_ingestion.app.storage.user_repository import (
            UserRepository,
        )
        with Session(sync_engine) as session:
            UserRepository(session).seed_default_users()
        logger.info("Default multi-tenant authentication accounts seeded successfully.")
    except Exception as e:
        logger.warning("Database schema auto-creation or user seed skipped: %s", e)

    yield

    logger.info("Shutting down Document Ingestion Service.")
    if hasattr(async_engine, "dispose"):
        res = async_engine.dispose()
        if hasattr(res, "__await__"):
            await res


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
### 🌐 Interactive Web Applications:
- 👉 **[Launch Main Agent Chat & Ingestion Dashboard](/ui)**
- 🔐 **[Launch Login & Signup Portal](/login)**

High-throughput multimodal document ingestion service for the Multi-Agent RAG platform.
""",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):
    """Injects correlation ID across request context and response headers."""
    cid = request.headers.get("X-Correlation-ID")
    cid = set_correlation_id(cid)
    response = await call_next(request)
    response.headers["X-Correlation-ID"] = cid
    return response


# Global Exception Handler
@app.exception_handler(RAGException)
async def rag_exception_handler(request: Request, exc: RAGException):
    logger.warning("Handled RAG domain exception: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": exc.__class__.__name__, "message": exc.message, "details": exc.details},
    )


# Register Routers
app.include_router(health_router)
app.include_router(ui_router)
app.include_router(auth_router, prefix="/api/v1")
app.include_router(upload_router, prefix="/api/v1")
app.include_router(document_router, prefix="/api/v1")
app.include_router(processing_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")

from pathlib import Path
from fastapi.staticfiles import StaticFiles
FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

from pathlib import Path
from fastapi.responses import HTMLResponse

HTML_FILE = Path(__file__).resolve().parent / "ui" / "index.html"
LOGIN_HTML_FILE = Path(__file__).resolve().parent / "ui" / "login.html"


@app.get("/", response_class=HTMLResponse, summary="Interactive UI Dashboard Root")
async def root():
    """Serves the interactive UI dashboard at the root URL."""
    if HTML_FILE.exists():
        return HTMLResponse(
            content=HTML_FILE.read_text(encoding="utf-8"),
            status_code=status.HTTP_200_OK,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return HTMLResponse(
        content="<h1>UI Dashboard template not found</h1>",
        status_code=status.HTTP_404_NOT_FOUND,
    )


@app.get("/login", response_class=HTMLResponse, summary="User Authentication & Login Portal")
async def login_portal():
    """Serves the login page."""
    if LOGIN_HTML_FILE.exists():
        return HTMLResponse(
            content=LOGIN_HTML_FILE.read_text(encoding="utf-8"),
            status_code=status.HTTP_200_OK,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return HTMLResponse(
        content="<h1>Login page not found</h1>",
        status_code=status.HTTP_404_NOT_FOUND,
    )


@app.get("/signup", response_class=HTMLResponse, summary="User Registration Portal")
async def signup_portal():
    """Serves the signup registration page."""
    if LOGIN_HTML_FILE.exists():
        return HTMLResponse(
            content=LOGIN_HTML_FILE.read_text(encoding="utf-8"),
            status_code=status.HTTP_200_OK,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return HTMLResponse(
        content="<h1>Signup page not found</h1>",
        status_code=status.HTTP_404_NOT_FOUND,
    )



@app.get("/api/v1/info", summary="Service Metadata")
async def service_info():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "online",
        "ui": "/ui",
        "docs": "/docs",
    }
