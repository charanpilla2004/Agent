# Agent 15 — Claim and Citation Verification Agent

Production verification gate for the multi-tenant, multi-agent RAG system (`track: context_generation`).

## Key Capabilities
- **Fail-Closed Tenant & KB Isolation:** Rejects cross-tenant evidence, unauthorized KBs, revoked/archived documents, and sanitizes prompt-injection payloads inside retrieved chunks before verification runs.
- **Atomic Claim Decomposition & Classification:** Breaks answers into independent claims classified across numerical, financial, percentage, date, entity, conditional, comparative, causal, negative, temporal, and procedural categories.
- **Batched Citation Provenance Validation:** Validates existence, chunk-to-document linkage, document version, revocation lifecycle, page/section location, and hash integrity via single-round DB queries.
- **Multi-Modal Verification Engines:**
  - 3-way NLI (`ENTAILMENT`, `CONTRADICTION`, `NEUTRAL`) with deterministic polarity + lexical grounding calibration (never auto-downloading large HF models at startup).
  - Exact `Decimal` financial/unit/multiplier/derived arithmetic verifier (`$5K` vs `$5M`, rounding tolerance checks).
  - Unambiguous date & fiscal-period verifier refusing to guess `DD/MM/YYYY` vs `MM/DD/YYYY`.
  - Entity & subject-object relationship verifier (`A acquired B` vs `B acquired A`).
  - Condition/exception/cap omission detector (`only if`, `unless`, `minimum 1 year`).
  - Cross-document conflict preservation detector.
- **Non-Averaging Critical Claim Hard Gates:** One contradicted or fabricated critical claim never averages out behind other supported claims. Bounded regeneration (`max_regeneration_attempts=2`) builds targeted Agent 14 repair payloads and never auto-approves failed answers when retries exhaust.

## API Endpoints
- `POST /api/v1/verification/verify`
- `POST /api/v1/verification/claims`
- `POST /api/v1/verification/citations`
- `GET /api/v1/verification/{request_id}`
- `GET /health` & `GET /ready` (Gateway aliases: `/api/v1/verification/health`, `/api/v1/verification/ready`, `/api/v1/verification/metrics`)
