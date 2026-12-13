# Agent 10 — Hybrid Retrieval and Fusion Agent (`agents/agent_10_hybrid_retrieval_fusion/`)

Production **Reciprocal Rank Fusion (RRF)** and **Weighted RRF** orchestrator uniting **Agent 08 (Dense Retrieval)** and **Agent 09 (Sparse BM25 Retrieval)** across **Agent 07** multi-query variants (`original`, `rewritten`, `expanded`, `rag_fusion`, `decomposed`, `hyde`) while enforcing strict tenant & version-aware deduplication and subquestion coverage.

## Repository Alignment Note
In this codebase:
- **Agent 07** (`agent_07_query_transformation_decomposition`) supplies query variants and decompositions.
- **Agent 08** (`agent_08_dense_retrieval`) supplies semantic cosine dense candidates.
- **Agent 09** (`agent_09_sparse_retrieval`) supplies lexical Okapi BM25 / exact identifier candidates.
- **Agent 10** (`agent_10_hybrid_retrieval_fusion`) executes RRF / Weighted RRF fusion and emits `HybridFusionResponse` consumed by downstream **Agent 11** (Cross-Encoder Reranking) and `ChatOrchestrator`.

## Endpoints
- `POST /api/v1/agent-10/fusion`
- `GET /api/v1/agent-10/health`
- `GET /api/v1/agent-10/ready`
- `GET /api/v1/agent-10/config`
- `GET /api/v1/agent-10/metrics`
