# Agent 12 — Evidence Evaluation and Adaptive Retrieval Agent

Stage 8 of the Query Understanding & Retrieval Pipeline (`agents/agent_12_evidence_evaluation_adaptive/`).

## Purpose
Agent 12 evaluates evidence returned by Agents 08–11 before response generation:
- Validates tenant isolation (fail-closed cross-tenant security gate).
- Evaluates chunk & component relevance (reusing Agent 11 Cross-Encoder scores, cosine similarity, lexical/synonym signals, and optional prompt-injection-guarded LLM judge).
- Scores question component coverage reusing Agent 07's decomposition with non-overridable critical-component gating.
- Deduplicates exact SHA-256 & semantic near-duplicates without dropping differing numeric/clause facts.
- Detects numeric, unit-normalized, currency-normalized, and polarity contradictions resolved via a 7-level hierarchy (effective date -> jurisdiction/scope -> condition -> approval status -> authority tier -> document version -> supersession).
- Enforces configurable tenant authority tiers and temporal/lifecycle freshness (current, historical-valid, expired, future-effective, revoked, superseded, draft-only, stale vector metadata).
- Implements CRAG-inspired (`CORRECT`, `AMBIGUOUS`, `INCORRECT`) classification and Self-RAG-inspired reflection tokens (`RETRIEVE`, `ISREL`, `ISSUP`, `ISUSE`).
- Executes bounded adaptive retrieval loops (delegating reformulation cleanly to Agent 07) with strict round/candidate/latency/stagnation limits and safe abstention/escalation guidance.

## API Endpoints
- `POST /api/v1/agent-12/evaluate` — Authenticated, async threadpool-offloaded evidence evaluation.
- `GET /api/v1/agent-12/evaluations/{request_id}` — Tenant-scoped evaluation & retry audit trail lookup.
- `GET /api/v1/agent-12/health` — Service & policy health check.
- `GET /api/v1/agent-12/metrics` — Prometheus metrics endpoint.

## Running Tests
```bash
python3 -m pytest agents/agent_12_evidence_evaluation_adaptive/tests/ -v
```
