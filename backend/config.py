"""Application configuration using Pydantic Settings."""
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for Document Ingestion Microservice."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "Agent 01 - Document Ingestion Service"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = "development"
    DEBUG: bool = True
    PORT: int = 8000
    HOST: str = "0.0.0.0"
    SECRET_KEY: str = "secret-rag-key-change-in-production"

    # Base Storage
    STORAGE_BASE_DIR: str = "./storage_data"
    MAX_FILE_SIZE_MB: int = 100
    ALLOWED_EXTENSIONS: str = "pdf,docx,doc,pptx,ppt,xlsx,xls,csv,txt,html,png,jpg,jpeg,tiff,bmp"

    # PostgreSQL Database
    DATABASE_URL: str = "postgresql+asyncpg://rag_user:rag_password@localhost:5432/document_ingestion_db"
    DATABASE_SYNC_URL: str = "postgresql://rag_user:rag_password@localhost:5432/document_ingestion_db"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    # Celery & Message Broker
    CELERY_BROKER_URL: str = "amqp://guest:guest@localhost:5672//"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"
    CELERY_TASK_DEFAULT_QUEUE: str = "document_ingestion"

    # Object Storage (MinIO / S3)
    USE_S3: bool = False
    S3_ENDPOINT_URL: str = "http://localhost:9000"
    S3_ACCESS_KEY: str = "minioadmin"
    S3_SECRET_KEY: str = "minioadmin"
    S3_BUCKET_NAME: str = "documents"
    S3_REGION: str = "us-east-1"

    # Ingestion & OCR Engines
    PRIMARY_PDF_ENGINE: str = "docling"  # 'docling', 'pdfplumber', 'pypdf'
    ENABLE_OCR: bool = True
    OCR_ENGINE: str = "paddleocr"  # 'paddleocr', 'tesseract'
    OCR_LANGUAGES: str = "en"
    OCR_CONFIDENCE_THRESHOLD: float = 0.60
    MAX_CONCURRENT_PAGES: int = 8

    # Security & Limits
    ENABLE_VIRUS_SCAN: bool = False
    DEFAULT_TENANT_ID: str = "default_tenant"
    MAX_DAILY_INGESTION_PAGES_PER_TENANT: int = 10000

    # Gemini & Generative AI
    GEMINI_API_KEY: str = ""
    GOOGLE_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-1.5-flash"
    GROK_API_KEY: str = ""
    XAI_API_KEY: str = ""
    GROK_MODEL: str = "grok-2-latest"

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {ext.strip().lower() for ext in self.ALLOWED_EXTENSIONS.split(",") if ext.strip()}

    @property
    def storage_path(self) -> Path:
        p = Path(self.STORAGE_BASE_DIR).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def uploads_path(self) -> Path:
        p = self.storage_path / "uploads"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def extracted_path(self) -> Path:
        p = self.storage_path / "extracted"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def images_path(self) -> Path:
        p = self.storage_path / "images"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def temp_path(self) -> Path:
        p = self.storage_path / "temporary"
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()

