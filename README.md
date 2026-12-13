# Multi-Agent Enterprise RAG Platform

A modular, enterprise-grade Multi-Agent Retrieval-Augmented Generation (RAG) system with strict separation of concerns across **Frontend**, **Backend**, **Database**, and **Autonomous Agents**.

---

## 🏛️ System Architecture

```text
/Users/charanpilla/Desktop/Agent/
│
├── 🎨 frontend/                     # Dedicated Presentation Layer
│   ├── index.html                   # Interactive Single-Page Dashboard (Upload dropzone, 7-stage Stepper, Live Logs)
│   ├── login.html                   # Multi-tenant Auth & Login Portal
│   └── README.md                    # Frontend documentation
│
├── ⚙️ backend/                      # Unified API Gateway & Server
│   ├── main.py                      # FastAPI application entrypoint & static template server
│   ├── config.py                    # Environment settings & physical paths
│   ├── dependencies.py              # Dependency injection (AuthContext, AsyncSession)
│   ├── api/                         # Modular REST API Controllers
│   │   ├── upload_routes.py         # File ingestion & registry
│   │   ├── processing_routes.py     # 7-stage telemetry & live logs polling
│   │   ├── document_routes.py       # Document catalog & metadata
│   │   ├── auth_routes.py           # Multi-tenant authentication & JWT
│   │   ├── chat_routes.py           # Conversational Agent Orchestrator
│   │   ├── ui_routes.py             # UI & ecosystem topology routes
│   │   └── health_routes.py         # Liveness and readiness health checks
│   ├── security/                    # Security, rate limits, malware scanning, tenant isolation
│   └── monitoring/                  # OpenTelemetry tracing, Prometheus metrics, structured logs
│
├── 💾 database/                     # Dedicated Database & Persistence Layer
│   ├── connection.py                # Resilient DB engine (SQLite default / PostgreSQL)
│   ├── models.py                    # SQLAlchemy ORM declarative models (Document, Page, Element, Job, User)
│   ├── repositories/                # Domain Data Access Object (DAO) pattern
│   │   ├── document_repository.py   # Document metadata persistence
│   │   ├── element_repository.py    # Extracted text & table element queries
│   │   ├── job_repository.py        # Background task & telemetry records
│   │   ├── page_repository.py       # Page classification & OCR states
│   │   └── user_repository.py       # Multi-tenant accounts & authentication
│   └── scripts/                     # Schema initialization and migration utilities
│
├── 🤖 agents/                       # Autonomous Multi-Agent Pipelines
│   ├── agent_01_document_ingestion/ # Agent 01: Ingestion, Layout Analysis, Normalization
│   │   ├── core/                    # Pipeline orchestration, validation, routing
│   │   ├── extractors/              # Multimodal extractors (PDF, Office, CSV, HTML, Image)
│   │   ├── pipelines/               # Pipeline execution engines
│   │   ├── processors/              # Layout, table, chart, formula & OCR processors
│   │   ├── transformations/         # Canonical normalizer, cleaner, reading order
│   │   └── tasks/                   # Celery & asynchronous background workers
│   ├── agent_02_chunking_enrichment/# Agent 02: Semantic Chunking & Enrichment
│   └── agent_03_indexing_embedding/ # Agent 03: Dense Vector & BM25 Hybrid Indexing
│
├── 📦 shared/                       # Cross-Cutting Schemas & Enterprise Contracts
│   ├── common/                      # Constants, Enums, Error definitions
│   ├── events/                      # EventBus & Inter-Agent Event Contracts
│   └── schemas/                     # Canonical DocumentManifest schema
│
└── 🗄️ storage_data/                 # Physical File & Database Storage
    ├── ingestion.db                 # SQLite Relational Database
    ├── uploads/                     # Original raw uploaded documents
    └── tenants/                     # Canonical manifest contracts (manifest.json)
```

---

## 🔗 How All Components Connect Together

```
                  ┌──────────────────────────────┐
                  │          FRONTEND            │
                  │   (index.html / login.html)  │
                  └──────────────┬───────────────┘
                                 │ HTTP / REST / SSE
                                 ▼
                  ┌──────────────────────────────┐
                  │          BACKEND             │
                  │       (backend/main.py)      │
                  └──┬────────────────────────┬──┘
                     │                        │
       Invokes Task  │                        │ Session / Queries
                     ▼                        ▼
       ┌───────────────────────────┐   ┌──────────────────────────┐
       │          AGENTS           │   │         DATABASE         │
       │ (agent_01_document_ing)   │   │  (connection, models,    │
       │ (agent_02_chunking)       │◄──┤   repositories)          │
       │ (agent_03_indexing)       │   └──────────────┬───────────┘
       └─────────────┬─────────────┘                  │
                     │ Saves Raw & Manifest           │ Persists to disk
                     ▼                                ▼
       ┌──────────────────────────────────────────────────────────┐
       │                       STORAGE_DATA                       │
       │     (uploads/ | tenants/manifest.json | ingestion.db)    │
       └──────────────────────────────────────────────────────────┘
```

1. **Frontend $\leftrightarrow$ Backend**:
   - The user loads `http://localhost:8050/`. The backend serves `frontend/index.html`.
   - The user uploads a file. The frontend sends `POST /api/v1/upload` to the backend.
2. **Backend $\leftrightarrow$ Database**:
   - The backend validates tenant credentials and initializes database transactions using `database/connection.py`.
3. **Backend $\leftrightarrow$ Agents**:
   - The backend dispatches the file to `agents/agent_01_document_ingestion` for multimodal layout parsing, extraction, and canonical normalization.
4. **Agents $\leftrightarrow$ Database & Storage**:
   - Agent 01 saves the raw file to `storage_data/uploads/`, registers document metadata and extracted text elements into `database/repositories/`, generates the `manifest.json` contract in `storage_data/tenants/`, and fires a completion event for Agent 02.

---

## 🚀 Running the System

Start the platform with the quickstart script:
```bash
bash run.sh
```

Or run directly with Uvicorn:
```bash
python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8050 --reload
```

- **Interactive Dashboard**: [http://localhost:8050/](http://localhost:8050/)
- **Login Portal**: [http://localhost:8050/login](http://localhost:8050/login)
- **Interactive Swagger Docs**: [http://localhost:8050/docs](http://localhost:8050/docs)

