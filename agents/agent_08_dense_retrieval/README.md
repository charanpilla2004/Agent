# Agent 8 — Dense Retrieval Agent (`agents/agent_08_dense_retrieval/`)

Production multi-tenant semantic vector retrieval agent bridging **Agents 5, 6, and 7** to **ChromaDB** (`storage_data/chroma`) with strict tenant/RBAC/ABAC security filters, query-only dense embedding reuse (`BAAI/bge-small-en-v1.5`), bounded-concurrency multi-query search, parent-child expansion, and downstream candidate provenance for Agent 9/10 fusion.

## Architectural Alignment
- Reuses `Agent 04` ChromaDB storage (`rag_chunks_bge_small_v1`, `Cosine`, `384` dims) and `DenseEmbedder` (`is_query=True`) without re-embedding documents.
- Compiles Qdrant-compatible Filter ASTs (`must`, `should`, `must_not`, `MatchValue`, `MatchAny`, `MatchExcept`, `Range`) into ChromaDB `where` filters while preserving optional Qdrant SDK configuration compatibility.
- Preserves raw cosine/dot/euclidean similarity scores without performing RRF fusion or cross-encoder reranking inside Agent 8.

## Endpoints
- `POST /api/v1/agents/agent-08/retrieve` — Execute authenticated multi-tenant dense retrieval
- `GET /api/v1/agents/agent-08/health` — Liveness probe
- `GET /api/v1/agents/agent-08/ready` — Vector store & embedding service readiness probe
- `GET /api/v1/agents/agent-08/metrics` — Prometheus metrics
