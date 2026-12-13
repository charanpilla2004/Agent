# Agent 7 — Query Transformation and Decomposition Agent

## Overview
**Agent 7** transforms validated queries from upstream query routing into optimized, retrieval-ready queries while preserving original user intent, critical entities, numbers, dates, negations, comparisons, and tenant boundaries.

## Key Capabilities
- **Query Analysis**: Multi-label intent analysis, complexity detection, ambiguity detection & clarification generation, hybrid NER/enterprise entity extraction, RAKE + TF-IDF keyword/acronym separation.
- **Selective Transformations**: Follow-up & coreference resolution, constraint-preserving query rewriting, terminology/synonym expansion, dense/sparse/hybrid multi-query generation, HyDE hypothetical document embedding via existing `DenseEmbedder`, comparative/compound question decomposition, and NetworkX DAG multi-hop planning.
- **Validation & Budget Enforcement**: Intent/entity/constraint/semantic validators with 1x repair retry, type-aware deduplication, requirement coverage verification, complexity-tiered query budgets, and SQLite/PostgreSQL lineage persistence.

## API Endpoints (`/api/v1`)
- `POST /api/v1/agent-7/transform` — Authenticated query transformation & execution plan generation.
- `GET /api/v1/agent-7/health` — Agent health, feature status & DB connectivity check.
- `GET /api/v1/agent-7/requests/{request_id}` — Authorized query lineage and budget history.
- `GET /api/v1/agent-7/metrics` — Prometheus metrics.

## Commands
```bash
# Start unified gateway (includes Agents 1-7)
python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8050 --reload

# Start Agent 7 standalone service
python3 -m uvicorn agents.agent_07_query_transformation_decomposition.app.main:app --host 0.0.0.0 --port 8007

# Run Agent 7 automated tests
python3 -m pytest agents/agent_07_query_transformation_decomposition/tests/ -v
```
