# Agent 01: Document Ingestion Service

Part of the **Multi-Agent RAG Platform**. This service handles document ingestion, security validation, automated page classification, deep content extraction (text, tables, formulas, charts, images), reading-order reconstruction, normalization, and manifest generation for downstream Agent 2.

---

## Architecture Overview

```
                                      ┌──────────────────────────────────────────────────────────┐
                                      │                     FastAPI Layer                        │
                                      │  /api/v1/upload  /api/v1/documents  /api/v1/processing  │
                                      └────────────────────────────┬─────────────────────────────┘
                                                                   │
                                                                   ▼
                                      ┌──────────────────────────────────────────────────────────┐
                                      │                     Core Validation                      │
                                      │        file_validator.py  &  document_registry.py        │
                                      └────────────────────────────┬─────────────────────────────┘
                                                                   │
                                                                   ▼
                                      ┌──────────────────────────────────────────────────────────┐
                                      │                   Celery Queue Broker                    │
                                      │               RabbitMQ / Redis Task Worker               │
                                      └────────────────────────────┬─────────────────────────────┘
                                                                   │
                                                                   ▼
                                      ┌──────────────────────────────────────────────────────────┐
                                      │              Document Analyzer & Classifier              │
                                      │         document_analyzer.py & page_classifier.py        │
                                      └────────────────────────────┬─────────────────────────────┘
                                                                   │
                                                                   ▼
                                      ┌──────────────────────────────────────────────────────────┐
                                      │                    Processing Router                     │
                                      │                  processing_router.py                    │
                                      └──────┬─────────────────────┼──────────────────────┬──────┘
                                             │                     │                      │
                                             ▼                     ▼                      ▼
                                    ┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
                                    │  Digital PDF    │   │   Scanned PDF   │   │  Office / Img   │
                                    │    Pipeline     │   │ (PaddleOCR Pipe)│   │    Pipeline     │
                                    └────────┬────────┘   └────────┬────────┘   └────────┬────────┘
                                             │                     │                     │
                                             └─────────────────────┼─────────────────────┘
                                                                   │
                                                                   ▼
                                      ┌──────────────────────────────────────────────────────────┐
                                      │               Transformations & Normalizer               │
                                      │   cleaner.py -> reading_order.py -> normalizer.py        │
                                      └────────────────────────────┬─────────────────────────────┘
                                                                   │
                                                                   ▼
                                      ┌──────────────────────────────────────────────────────────┐
                                      │                     Canonical Output                     │
                                      │           manifest_schema.py -> DB & S3 Storage          │
                                      │                  Ready for Agent 2                       │
                                      └──────────────────────────────────────────────────────────┘
```

---

## Directory Modules

| Directory | Responsibility |
|---|---|
| `app/api/` | Upload, document query, status, and health endpoints. |
| `app/core/` | Ingestion orchestrator, router, registry, analyzer, and classifiers. |
| `app/extractors/` | Docling, PDF, DOCX, PPTX, XLSX, HTML, and Image raw extractors. |
| `app/processors/` | Specialized engines: OCR, tables, images, charts, formulas, layout. |
| `app/pipelines/` | End-to-end extraction pipelines tailored by document archetype. |
| `app/transformations/` | Cleaning, reading-order reconstruction, normalization, deduplication. |
| `app/schemas/` | Pydantic v2 domain schemas (Manifest, Page, Element, Table, Job). |
| `app/tasks/` | Distributed asynchronous Celery tasks. |
| `app/storage/` | PostgreSQL async repositories and S3/MinIO/Local object storage. |
| `app/security/` | Virus scanning, tenant isolation, and processing limits. |
| `app/monitoring/` | Structured logging, Prometheus metrics, tracing, quality telemetry. |
| `app/utils/` | File hashing, page geometric calculations, image transformations. |

---

## Quickstart

### 1. Environment Setup
```bash
cp .env.example .env
pip install -r requirements.txt
```

### 2. Initialize Database Tables
```bash
python scripts/create_tables.py
```

### 3. Run FastAPI Application
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open your browser to:
- **Interactive UI Dashboard**: `http://localhost:8000/ui` (or `http://localhost:8000/`)
- **Interactive Swagger Docs**: `http://localhost:8000/docs`
- **Prometheus Metrics**: `http://localhost:8000/metrics`

### 4. Run Celery Worker
```bash
bash scripts/run_worker.sh
```

---

## Interactive Dashboard UI Features

The built-in web console at `/ui` provides full real-time orchestration observability:
1. **Dropzone Ingestion & Quick Samples**: Upload files directly or click "Sample Article" / "Sample Financial CSV" for instant 1-click testing.
2. **Real-Time 5-Stage Stepper & Terminal Console**: Visualizes live progress across Validation, Analysis, Extraction (Docling/OCR), Normalization, and Manifest delivery to Agent 2.
3. **Document Catalog**: Search, filter by tenant or status, inspect version history (v1, v2), and trigger document reprocessing.
4. **Document Inspector & Manifest Visualizer**: Deep inspection of extracted elements (headings, paragraphs, tables, images, formulas), quality telemetry (OCR confidence, character count, token estimate), and one-click copy of the canonical `DocumentManifest` contract.
5. **Agent Orchestration Topology**: Interactive visual map tracking status and message queues across all 6 agents in the Multi-Agent RAG ecosystem.
```bash
bash scripts/run_worker.sh
```

