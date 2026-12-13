# Agent 05: Query Intake and Validation Agent

## 1. Purpose
Agent 05 (`agent_05_query_intake_validation`) is the deterministic security, validation, normalization, language-detection, rate-limiting, and tracing gateway for the Query Understanding & Retrieval pipeline. It ensures every incoming chatbot request is authenticated, authorized, syntactically clean, within configured bounds, durably audited, and safely dispatched to Agent 06 (`agent_06_query_intent_routing`) without invoking LLMs or Agent 04.

## 2. Responsibilities (12 Stages)
1. **Frontend Request Intake:** Receives `POST /api/v1/chat/messages`, reads verified caller identity, enforces payload byte limits, and produces uniform JSON responses.
2. **Request Schema Validation:** Strictly validates `conversation_id`, `session_id`, and `message` via Pydantic v2 (`extra="forbid"`, `StrictStr`).
3. **Conversation & Session Validation:** Fail-closed checks for conversation existence, tenant isolation, user ownership / allowed roles & groups, active status, session ownership, session-conversation binding, revocation, and expiry.
4. **Query Normalization:** NFC Unicode normalization, whitespace/line-ending cleanup, encoding safety, and punctuation/multiline preservation without mutating `original_query`.
5. **Empty & Length Validation:** Rejects empty/whitespace queries, enforces `MIN_QUERY_CHARS`, `MAX_QUERY_CHARS`, and `MAX_QUERY_TOKENS` using `AutoTokenizer` (with deterministic fallback) without silent truncation.
6. **Language Detection:** Deterministic script + stopword/heuristic + optional `langdetect` classification supporting configurable languages (`en,hi`), short-query `UNKNOWN`, mixed-language `MIXED_SUPPORTED`, and `UNSUPPORTED_LANGUAGE`.
7. **Malformed Input Detection:** Rejects invalid JSON, non-UTF8, null bytes, and forbidden control chars while preserving syntactically valid adversarial text (e.g. prompt injection) for downstream policy agents.
8. **Request & Trace ID Generation:** Mints UUIDv4 `request_id`, propagates/mints W3C `traceparent` (`trace_id`), and creates OpenTelemetry spans.
9. **Original Query Preservation:** Stores both `original_query` and `normalized_query` while keeping operational logs free of raw queries/tokens.
10. **Request Metadata Management:** Persists audit/telemetry records to `chat_requests` (`tenant_id`, `user_id`, `language`, `status`, latency, etc.).
11. **Rate Limiting & Abuse Protection:** Sliding-window per-user, per-tenant, per-IP, and burst protection backed by atomic Redis Lua scripts (with configurable local fallback), returning HTTP `429` + `Retry-After`.
12. **Validated Request Creation & Dispatch:** Emits frozen `ValidatedQuery` to Agent 06 (`internal`, `rest`, or `queue` transport) and never invokes Agent 04.

## 3. Architecture Diagram
```
Frontend / Client
   │  POST /api/v1/chat/messages (Bearer JWT + W3C traceparent)
   ▼
[RequestContextMiddleware]  ──▶ Payload byte cap (413) + request_id / trace_id
   │
   ▼
[Authentication Dependency] ──▶ Verify HS256 JWT + DB active user + tenant_id
   │
   ▼
[QueryIntakeService]
   ├── Idempotency check (chat_requests)
   ├── Stage 2:  SchemaValidationService (Pydantic extra="forbid")
   ├── Stage 11: RateLimitService (Redis Lua sliding-window / fallback -> 429)
   ├── Stage 3:  ConversationValidationService (ownership, tenant, session -> 403)
   ├── Stage 4/7/9: QueryNormalizationService + MalformedInputDetector
   ├── Stage 5:  QueryLengthValidationService (chars + tokenizer -> 400)
   ├── Stage 6:  LanguageDetectionService (en, hi, mixed, short -> 422)
   ├── Stage 10: MetadataService -> RequestRepository (chat_requests)
   └── Stage 12: Agent06Dispatcher ──▶ Agent 06 (Query Intent & Routing)
```

## 4. Request Lifecycle
1. `RequestContextMiddleware` assigns `request_id`, extracts/mints `traceparent`, and rejects requests > `MAX_PAYLOAD_BYTES` (`413`).
2. `require_authenticated_identity` verifies Bearer JWT (or `auth_token` cookie if enabled) and active DB user (`401` on failure).
3. `MalformedInputDetector.parse_json_bytes` rejects null bytes, invalid UTF-8, or malformed JSON (`400`).
4. `QueryIntakeService.process_chat_message` validates idempotency (`409` on conflict), Pydantic schema (`422`), rate limits (`429`), conversation/session ownership (`403`), normalization, length/tokens (`400`), language policy (`422`), records `chat_requests`, and dispatches immutable `ValidatedQuery` to Agent 06.

## 5. API Endpoints
* `POST /api/v1/chat/messages` — Validate and dispatch user chat query
* `POST /api/v1/chat/conversations` — Create an owned conversation and active session
* `GET /api/v1/chat/conversations` — List caller's active conversations
* `GET /api/v1/agent5/health/live` — Liveness probe
* `GET /api/v1/agent5/health/ready` — Readiness probe (DB + Redis)
* `GET /api/v1/agent5/metrics` — Prometheus metrics

### 6. Input Schema (`ChatMessageRequest`)
```json
{
  "conversation_id": "CONV-101",
  "session_id": "SESSION-101",
  "message": "What is our leave policy?"
}
```
Extra fields (such as `tenant_id` or `user_id`) are forbidden (`422 UNEXPECTED_FIELDS`).

### 7. Output Schema (`ChatIntakeResponse` / `ValidatedQuery`)
```json
{
  "request_id": "8c5d9a14-...",
  "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
  "tenant_id": "tenant_101",
  "user_id": "USER-101",
  "user_role": "editor",
  "conversation_id": "CONV-101",
  "session_id": "SESSION-101",
  "original_query": "What is our leave policy?",
  "normalized_query": "What is our leave policy?",
  "language": "en",
  "language_name": "English",
  "language_status": "SUPPORTED",
  "status": "VALIDATED",
  "received_at": "2026-12-12T10:30:00Z",
  "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-...-01",
  "dispatch_status": "AWAITING_AGENT_06_HANDLER",
  "next_agent": "agent_06_query_intent_routing"
}
```

### 8. Error Response Schema (`ErrorResponse`)
```json
{
  "request_id": "8c5d9a14-...",
  "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
  "status": "REJECTED",
  "error": {
    "code": "QUERY_TOO_LONG",
    "message": "The query exceeds the configured maximum length.",
    "details": {}
  }
}
```

## 9. Database Schema & Migrations
Defined in [`database/models.py`](../../database/models.py) and auto-created via SQLAlchemy `Base.metadata.create_all` (compatible with SQLite and PostgreSQL):
* `conversations` — `id`, `tenant_id`, `user_id`, `allowed_roles`, `allowed_group_ids`, `status`, `is_active`, timestamps; indexed on `(tenant_id, user_id)` and `(tenant_id, is_active)`.
* `user_sessions` — `id`, `tenant_id`, `user_id`, `conversation_id`, `is_active`, `is_revoked`, `revoked_at`, `expires_at`, `last_seen_at`; indexed on `(tenant_id, user_id)` and `(conversation_id)`.
* `chat_requests` — `id`, `request_id`, `trace_id`, `correlation_id`, `idempotency_key`, `idempotency_payload_hash`, `tenant_id`, `user_id`, `conversation_id`, `session_id`, `original_query`, `normalized_query`, `language`, `language_confidence`, `language_status`, `query_char_length`, `query_token_count`, `status`, `error_code`, `api_version`, `agent_version`, `processing_duration_ms`, `received_at`, `completed_at`, `created_at`.
  Retention cleanup is supported via `RequestRepository.purge_expired_records(retention_days)`.

## 10. Authentication & Tenant Security
* Uses `decode_access_token` (HS256) and `UserRepository` (`users` table).
* **Fail-closed:** Missing/expired/invalid tokens, inactive accounts, or mismatched tenant claims always return HTTP `401`.
* Client-supplied `X-Tenant-ID`, `X-User-ID`, or body identity fields are ignored/rejected; tenant and user come solely from verified authentication.

## 11. Conversation & Session Validation
* Enforces conversation existence, tenant match (uniform `CONVERSATION_ACCESS_DENIED` avoids cross-tenant enumeration), owner or allowed role/group check, active status, session ownership, session-conversation binding, non-revocation, and expiration.

## 12. Normalization Policy
* Configurable `NormalizationPolicy` (`PRESERVE_LINE_BREAKS=true`, `COLLAPSE_WHITESPACE=true`) applying Unicode NFC normalization and safe whitespace cleanup without altering punctuation, multilingual characters, or `original_query`.

## 13. Language Detection Strategy
* Zero-LLM pipeline: Unicode non-Latin script classification (e.g., Devanagari `hi`) + English/European stopword & diacritic scoring + optional `langdetect` fallback.
* Short queries (`< MIN_LANG_DETECT_CHARS` and `< 2` words) return `UNKNOWN` instead of false positives.
* Mixed queries containing a supported language return `MIXED_SUPPORTED` when `ALLOW_MIXED_LANGUAGE=true`.

## 14. Rate-Limiting Strategy
* Atomic Redis Lua sliding-window counters (`ZREMRANGEBYSCORE` + `ZCARD` + `ZADD` + `PEXPIRE`) across burst, user, tenant, and trusted-IP scopes.
* Spoofed `X-Forwarded-For` headers are ignored unless `TRUST_PROXY_HEADERS=true` and peer IP is in `TRUSTED_PROXY_IPS`.
* Falls back to `InMemorySlidingWindowBackend` when `REDIS_URL` is unset or `RATE_LIMIT_FAIL_OPEN=true`.

## 15. Request & Trace ID Lifecycle
* Extracts valid incoming W3C `traceparent` or creates a 32-hex `trace_id`, records OpenTelemetry spans, and injects `X-Request-ID`, `X-Trace-ID`, and `traceparent` into responses and Agent 06 dispatches.

## 16. Agent 6 Integration
* Dispatches frozen `ValidatedQuery` via `Agent06Dispatcher` (`internal`, `rest` with bounded retries on transient 5xx/timeouts only, or `queue`). Agent 05 never invokes Agent 04.

## 17. Environment Configuration
See [`.env.example`](.env.example).

## 18. Installation Instructions
```bash
pip install -r requirements.txt
# Optional for distributed Redis rate limiting & extra Latin language fallback:
pip install redis langdetect
```

## 19. Run Commands
Standalone Agent 05 microservice:
```bash
python3 -m uvicorn agents.agent_05_query_intake_validation.app.main:app --host 0.0.0.0 --port 8005 --reload
```
Unified platform gateway (includes Agent 05 on `/api/v1/chat/messages`):
```bash
python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8050 --reload
```

## 20. Test Commands
```bash
python3 -m pytest agents/agent_05_query_intake_validation/app/tests/ -v
```

## 21. Deployment Instructions
Build and run via `agents/agent_05_query_intake_validation/Dockerfile` with `DATABASE_URL` (PostgreSQL), `REDIS_URL` (Redis), `RATE_LIMIT_FAIL_OPEN=false`, and shared `SECRET_KEY`.

## 22. Failure-Handling Strategy
* **Deterministic failures (400/401/403/409/413/422/429):** Never retried; return canonical `ErrorResponse` and never dispatch to Agent 06.
* **Transient dependency failures (DB/Auth/Dispatcher 503):** Fail closed (`503`), emit Prometheus failure counters, and retry only idempotent/transient Agent 06 REST transport calls.
