# Agent 06 — Query Intent Classification, Routing, Query Decomposition & RAG-Fusion Planning Agent

## Overview
Agent 06 sits immediately downstream of **Agent 05 (Query Intake & Validation)** in the query pipeline. It inspects each validated query, builds conversation-context and immutable security context, performs hybrid classification, decomposes complex multi-part/comparison queries into dependency-checked sub-query DAGs, generates RAG-Fusion multi-query search plans, resolves authorized tenant Knowledge Bases and allowlisted SQL/API tools, selects the optimal retrieval strategy, and returns an immutable **Execution Plan (`Agent6Response`)** to the orchestrator.

Agent 06 **never** re-processes/re-embeds documents, executes SQL, invokes unrestricted HTTP endpoints, runs final vector retrieval, or generates final user answers.

## Implemented Workflow (19-Node Conditional StateGraph)
`input_validation` → `context_builder` → `intent_classification` → `domain_classification` → `resource_requirement_detection` → `query_type_classification` → `complexity_analysis` → `decomposition_detector` → [conditional: `query_decomposition` → `decomposition_validation`] → `rag_fusion_eligibility` → [conditional: `multi_query_generation` → `query_generation_validation`] → `metadata_registry_resolution` → `tool_registry_resolution` → `retrieval_strategy_selection` → `confidence_evaluation` → `fallback_handler` → `routing_decision`.

## Downstream RRF Location
Reciprocal Rank Fusion (`RRF_score(d) = Σ 1 / (k + rank_i(d))`) is implemented downstream of Agent 06 inside:
`multi_agent_rag/services/agent_01_document_ingestion/app/core/rrf_ranker.py` (`ReciprocalRankFusion`), invoked by `ChatOrchestrator`.

## API Endpoints (mounted at `/api/v1`)
- `POST /api/v1/agent-6/route` — Primary orchestrator endpoint returning the complete `Agent6Response` execution plan
- `POST /api/v1/agent-6/classify` — Hybrid classification & requirement detection diagnostic endpoint
- `POST /api/v1/agent-6/decompose` — Query decomposition + DAG dependency diagnostic endpoint
- `POST /api/v1/agent-6/generate-search-queries` — RAG-Fusion search-query generation diagnostic endpoint
- `GET /api/v1/agent-6/health` — Liveness & feature configuration status
- `GET /api/v1/agent-6/metrics` — Prometheus instrumentation

## Run Commands
```bash
# Start unified gateway (includes Agents 01-06)
python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8050 --reload

# Run Agent 06 standalone service
python3 -m uvicorn agents.agent_06_query_intent_routing.app.main:app --host 0.0.0.0 --port 8006

# Run Agent 06 tests
python3 -m pytest agents/agent_06_query_intent_routing/tests/ -v
```
