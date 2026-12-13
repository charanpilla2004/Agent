# Agent 9 — Sparse Retrieval Agent (`agents/agent_09_sparse_retrieval/`)

Production lexical search agent combining multi-field **Okapi BM25**, **exact keyword/identifier/clause matching**, **positional phrase & proximity search**, **currency-strict amounts & structured dates**, **safe AND/OR/NOT boolean parsing**, and **fail-closed multi-tenant pre-filtering** across both:
- `local_bm25`: Persistent SQLite-backed Okapi BM25 + positional inverted index engine (`agent_09_sparse_documents`, `agent_09_sparse_index_jobs`) with zero external dependencies and automatic sync from `document_chunks`.
- `elasticsearch` / `opensearch`: Full HTTP REST DSL + TLS + Bulk + Mapping/Alias client via `httpx`.

## Endpoints
- `POST /api/v1/agents/agent-09/retrieve` (and root `/retrieve` in standalone app)
- `POST /api/v1/agents/agent-09/index`
- `POST /api/v1/agents/agent-09/index/bulk`
- `DELETE /api/v1/agents/agent-09/documents/{document_id}`
- `GET /api/v1/agents/agent-09/health`
- `GET /api/v1/agents/agent-09/index/status`
- `GET /api/v1/agents/agent-09/metrics`
