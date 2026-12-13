# Agent 11 — Cross-Encoder Reranking Agent (`agents/agent_11_cross_encoder_reranking/`)

Production PyTorch Cross-Encoder reranking service receiving fused retrieval candidates from **Agent 10** and reordering them using pinned HuggingFace Transformer sequence-classification models (`BAAI/bge-reranker-v2-m3`, optional comparison/fallback `cross-encoder/ms-marco-MiniLM-L-6-v2`) with adaptive OOM batching, circuit breaker, tenant-isolated score caching, calibrated threshold policies, optional MMR/doc diversity, and graceful `FALLBACK_TO_FUSION`.

## Endpoints
- `POST /api/v1/agent-11/rerank` (offloaded off event loop via `asyncio.to_thread`)
- `GET /api/v1/agent-11/health`
- `GET /api/v1/agent-11/ready`
- `GET /api/v1/agent-11/models`
- `GET /api/v1/agent-11/metrics`
