# Autonomous Multi-Agent Systems Layer

This directory holds the specialized, decoupled agents in the Multi-Agent RAG ecosystem.

## 🤖 Agents
- **`agent_01_document_ingestion/`**: 
  - Multimodal Parsing & Extraction (PDF, Office, CSV, HTML, Images).
  - Layout Preservation, Reading Order Recovery, and Content Normalization.
  - Generates the canonical `DocumentManifest (v1.0.0)` contract.
- **`agent_02_chunking_enrichment/`**:
  - Subscribes to `document.ingestion.completed`.
  - Semantic chunking, heading hierarchy inheritance, and metadata contextualization.
- **`agent_03_indexing_embedding/`**:
  - Generates dense vector embeddings and BM25 sparse inverted indexes.

## 🔗 Connection to System
- Ingested files arrive via `backend/api/upload_routes.py`.
- Agents read/write database records via `database/repositories/`.
- Contracts are exchanged through `shared/schemas/manifest.py`.

