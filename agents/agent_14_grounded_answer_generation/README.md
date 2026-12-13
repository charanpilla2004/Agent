# Agent 14 — Grounded Answer Generation Agent

Second stage of the **Context Engineering and Answer Generation** track (`agents/agent_14_grounded_answer_generation/`).

## Capabilities
- Multi-provider async adapters via `httpx`: OpenAI (and OpenAI-compatible), Google Gemini, Anthropic Claude, Groq, and Local Ollama (`data_residency="local"`).
- Strict role separation (`system`, `developer`, `user`, `<<<UNTRUSTED_EVIDENCE>>>`), immutable versioned prompt registry with SHA-256 prompt hashing.
- Independent post-generation verification: atomic claim extraction, claim-to-evidence entailment, negation/polarity checks, exact numerical/currency/percentage/date/unit validation, intra-answer & source-conflict consistency checks, non-fabricated claim-level citations, and output credential/leakage scanning.
- SSE streaming (`POST /api/v1/agent14/generate/stream`) supporting both validated delivery (default) and explicitly labeled provisional deltas, heartbeats, disconnect & cancellation.
- Bounded retries with exponential backoff + jitter on transient errors, per-provider 3-state circuit breakers, and residency/capability-enforced provider fallback.
- Full SQLAlchemy audit persistence (`generation_requests`, `generation_attempts`, `prompt_versions`, `generation_outputs`, `generated_claims`, `generated_citations`, `generation_validation_results`).

## Commands
```bash
python3 -m pytest agents/agent_14_grounded_answer_generation/tests/ -v
uvicorn agents.agent_14_grounded_answer_generation.app.main:app --host 0.0.0.0 --port 8014
```
