# Agent 13 — Context Engineering and Assembly Agent

First stage of the **Context Engineering and Answer Generation** track (`agents/agent_13_context_engineering_assembly/`).

## Pipeline Stages (19-Node Conditional Workflow)
1. **Input Loading & Schema Validation** (`load_evidence`, `validate_input`)
2. **Fail-Closed Tenant, KB, ACL & Lifecycle Security** (`validate_security`)
3. **Conditional Parent-Child Context Expansion** via Agent 3 `ChunkModel` (`expand_parent_chunks`)
4. **Conditional Neighboring Chunk Retrieval** via Agent 3 sequential `chunk_index` (`retrieve_neighbor_chunks`)
5. **Exact SHA-256 & Composite Identity Deduplication** (`exact_deduplication`)
6. **MinHash LSH + Numerical/Negation-Guarded Near-Duplicate Detection** (`near_duplicate_detection`)
7. **Rule-Exception & Precondition Protection** (`detect_exceptions`)
8. **Scope/Version/Factual Conflict Detection** (`detect_conflicts`)
9. **Multi-Factor Configurable Prioritization** (`prioritize_evidence`)
10. **Protected-Evidence MMR Diversity Selection** (`mmr_selection`)
11. **Model-Aware Token Budgeting & Overflow Detection** (`calculate_token_budget`)
12. **Extractive Table/Dependency Compression + Fidelity Fallback** (`compress_context`)
13. **Atomic Proposition Extraction** (`extract_propositions`)
14. **Optional RAPTOR Hierarchical Summary Verification** (`retrieve_raptor_summaries`)
15. **Lost-in-the-Middle / Structural / Chronological Context Ordering** (`order_context`)
16. **Truthful Citation Reconstruction & Final Readiness Gate** (`validate_citations`, `validate_final_context`, `produce_context_package`)

## FastAPI Endpoints
- `POST /api/v1/agent-13/context/assemble`
- `POST /api/v1/agent-13/context/validate`
- `GET /api/v1/agent-13/context/{context_id}`
- `GET /api/v1/agent-13/health`
- `GET /api/v1/agent-13/ready`
- `GET /api/v1/agent-13/metrics`

## Agent 14 Integration
Agent 14 consumes `Agent13ContextPackage` (`evidence`, `propositions`, `exception_relationships`, `raptor_summaries`, `conflicts`, `formatted_context_text`, `validation`, `budget_breakdown`) cleanly whenever `status` is `READY_FOR_GENERATION` or `READY_WITH_WARNINGS`.

## Commands
```bash
# Run Agent 13 tests
python3 -m pytest agents/agent_13_context_engineering_assembly/tests/ -v

# Run standalone microservice
uvicorn agents.agent_13_context_engineering_assembly.app.main:app --host 0.0.0.0 --port 8013
```
