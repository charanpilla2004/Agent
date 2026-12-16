"""Configuration settings for Agent 06: Query Intent Classification, Routing, Decomposition & RAG-Fusion Planning."""
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_DOMAIN_TAXONOMY: Dict[str, Dict[str, Any]] = {
    "HR": {
        "subdomains": [
            "LEAVE_MANAGEMENT",
            "ATTENDANCE",
            "COMPENSATION",
            "RECRUITMENT",
            "EMPLOYEE_POLICIES",
            "PERFORMANCE_MANAGEMENT",
        ],
        "keywords": [
            "leave", "vacation", "pto", "sick leave", "casual leave", "maternity", "paternity",
            "attendance", "shift", "timesheet", "overtime", "salary", "payroll", "payroll discrepancy", "compensation",
            "bonus", "benefits", "insurance", "onboarding", "recruitment", "hiring", "candidate",
            "resume", "cv", "employee", "employees", "staff", "headcount", "department", "departments",
            "hr", "human resources", "appraisal", "performance review",
            "retention", "handbook", "holiday",
        ],
    },
    "FINANCE": {
        "subdomains": [
            "REVENUE",
            "EXPENSES",
            "CASH_FLOW",
            "BUDGETING",
            "TAXATION",
            "FINANCIAL_REPORTING",
        ],
        "keywords": [
            "revenue", "total revenue", "monthly revenue", "quarterly revenue",
            "expense", "expenses", "cash flow", "budget", "budgeting", "tax", "taxation",
            "gst", "vat", "invoice", "billing", "profit", "loss", "p&l", "ebitda", "balance sheet",
            "income statement", "audit", "reimbursement", "quarterly earnings", "financial", "fiscal",
            "accounting", "ledger", "accounts payable", "accounts receivable", "bank statement",
        ],
    },
    "SALES": {
        "subdomains": ["PIPELINE", "REVENUE_OPERATIONS", "ACCOUNTS", "PRICING", "QUOTES"],
        "keywords": [
            "sales", "deal", "deals", "pipeline", "quota", "lead", "leads", "prospect", "customer",
            "customers", "crm", "opportunity", "quote", "discount", "pricing", "commission", "arr", "mrr",
        ],
    },
    "MARKETING": {
        "subdomains": ["CAMPAIGNS", "BRAND", "CONTENT", "SEO_SEM", "ANALYTICS"],
        "keywords": [
            "campaign", "marketing", "brand", "seo", "sem", "conversion", "funnel", "ad spend",
            "ctr", "impressions", "social media", "newsletter", "webinar", "launch",
        ],
    },
    "TECHNOLOGY": {
        "subdomains": ["ARCHITECTURE", "INFRASTRUCTURE", "SECURITY", "DATA_ENGINEERING", "DEVOPS", "AI_ML"],
        "keywords": [
            "api", "sdk", "microservice", "architecture", "database", "sql", "vector", "chromadb",
            "rag", "llm", "python", "fastapi", "kubernetes", "docker", "deployment", "latency",
            "throughput", "password", "authentication", "encryption", "cybersecurity",
            "security", "security controls", "cybersecurity controls", "security policy", "security guidelines", "remote access", "remote employees", "vpn", "firewall",
            "access control", "sso", "mfa", "devops", "ci/cd", "cloud", "aws", "gcp", "server",
        ],
    },
    "OPERATIONS": {
        "subdomains": ["SUPPLY_CHAIN", "LOGISTICS", "FACILITIES", "SOP", "INCIDENT_MANAGEMENT"],
        "keywords": [
            "operations", "sop", "standard operating procedure", "logistics", "warehouse", "inventory",
            "delivery", "sla", "uptime", "incident", "escalation", "facilities", "shipping", "fulfillment",
        ],
    },
    "LEGAL": {
        "subdomains": ["CONTRACTS", "NDA", "IP", "DISPUTES", "TERMS_OF_SERVICE"],
        "keywords": [
            "contract", "agreement", "nda", "non-disclosure", "indemnity", "indemnification",
            "liability", "governing law", "jurisdiction", "clause", "arbitration", "patent",
            "trademark", "copyright", "legal", "terms and conditions", "msa", "dpa",
        ],
    },
    "COMPLIANCE": {
        "subdomains": ["DATA_PRIVACY", "SOC2", "ISO27001", "GDPR", "INTERNAL_AUDIT"],
        "keywords": [
            "compliance", "gdpr", "hipaa", "soc2", "iso", "iso27001", "pii", "redaction",
            "regulation", "regulatory", "audit trail", "retention", "policy violation", "governance",
        ],
    },
    "PROCUREMENT": {
        "subdomains": ["VENDOR_MANAGEMENT", "PURCHASE_ORDERS", "SOURCING", "CONTRACTS"],
        "keywords": [
            "procurement", "vendor", "vendors", "supplier", "purchase order", "po number", "rfp",
            "rfq", "sourcing", "tendering", "contract renewal",
        ],
    },
    "CUSTOMER_SUPPORT": {
        "subdomains": ["TICKETS", "SLA", "ESCALATIONS", "REFUNDS", "KNOWLEDGE_BASE"],
        "keywords": [
            "support", "ticket", "tickets", "helpdesk", "customer complaint", "refund", "warranty",
            "troubleshoot", "resolution time", "csat", "nps", "escalation",
        ],
    },
    "GENERAL": {
        "subdomains": ["OVERVIEW", "ANNOUNCEMENTS", "MISCELLANEOUS"],
        "keywords": ["company overview", "general", "announcement", "mission", "vision"],
    },
}


class Agent06Settings(BaseSettings):
    """Environment-driven settings for Agent 06."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Feature & Service Identity
    AGENT_6_ENABLED: bool = True
    APP_ENV: str = "development"
    SERVICE_NAME: str = "agent_06_query_intent_routing"
    AGENT_VERSION: str = "1.0.0"
    API_VERSION: str = "v1"
    AGENT_6_HOST: str = "0.0.0.0"
    AGENT_6_PORT: int = 8006
    LOG_LEVEL: str = "INFO"

    # Confidence Thresholds
    AGENT_6_CONFIDENCE_HIGH: float = Field(default=0.85, ge=0.0, le=1.0)
    AGENT_6_CONFIDENCE_MEDIUM: float = Field(default=0.65, ge=0.0, le=1.0)

    # Query Decomposition
    QUERY_DECOMPOSITION_ENABLED: bool = True
    QUERY_DECOMPOSITION_MAX_SUBQUERIES: int = Field(default=8, ge=1, le=20)
    QUERY_DECOMPOSITION_MAX_DEPTH: int = Field(default=2, ge=1, le=5)

    # RAG-Fusion Planning
    RAG_FUSION_ENABLED: bool = True
    RAG_FUSION_MIN_QUERIES: int = Field(default=2, ge=1, le=10)
    RAG_FUSION_MAX_QUERIES: int = Field(default=5, ge=1, le=10)
    RAG_FUSION_RRF_K: int = Field(default=60, ge=1, le=500)
    RAG_FUSION_TOP_K: int = Field(default=10, ge=1, le=100)

    # Context & History
    CONTEXT_MAX_HISTORY_TURNS: int = Field(default=6, ge=0, le=30)

    # Complexity Scoring Weights
    WEIGHT_SUBQUESTION: float = 15.0
    WEIGHT_DOCUMENT_SCOPE: float = 10.0
    WEIGHT_KB_SCOPE: float = 8.0
    WEIGHT_DOMAIN: float = 8.0
    WEIGHT_SQL_REQUIRED: float = 14.0
    WEIGHT_API_REQUIRED: float = 12.0
    WEIGHT_AGGREGATION: float = 10.0
    WEIGHT_COMPARISON: float = 14.0
    WEIGHT_CALCULATION: float = 10.0
    WEIGHT_CROSS_DOC: float = 12.0
    WEIGHT_DECOMPOSITION: float = 12.0
    WEIGHT_HYBRID_RETRIEVAL: float = 8.0

    # LLM & Classification Behavior
    USE_LLM_CLASSIFICATION: bool = True
    USE_LLM_DECOMPOSITION: bool = True
    USE_LLM_RAG_FUSION: bool = True
    USE_EMBEDDING_DOMAIN_MATCHING: bool = True
    LLM_TIMEOUT_SECONDS: float = Field(default=25.0, ge=0.5, le=60.0)
    LLM_PROVIDER: str = "gemini"
    LLM_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")

    # External / Registry / Broker Integrations
    METADATA_REGISTRY_URL: Optional[str] = None
    METADATA_REGISTRY_TIMEOUT: float = Field(default=3.0, ge=0.2, le=30.0)
    DATABASE_URL: str = "sqlite:///./storage_data/ingestion.db"
    RABBITMQ_URL: Optional[str] = None
    VECTOR_DB_PROVIDER: str = "chromadb"
    CHROMA_STORAGE_PATH: Path = Path("storage_data/chroma")
    CHROMA_HOST: Optional[str] = None
    CHROMA_PORT: Optional[int] = None
    COLLECTION_NAME: str = "rag_chunks_bge_small_v1"

    # Domain Registry Override (optional JSON path)
    DOMAIN_REGISTRY_PATH: Optional[str] = None


settings = Agent06Settings()
