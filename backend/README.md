# Backend Gateway & API Layer

This directory holds the FastAPI web application, API routes, authentication/security middleware, and telemetry monitoring.

## 📁 File Structure
- **`main.py`**: The unified FastAPI entrypoint. Connects the frontend templates, database lifespan, and registers all routers.
- **`config.py`**: Pydantic application settings and physical path configuration.
- **`dependencies.py`**: FastAPI dependency injection (database sessions, tenant security context).
- **`api/`**: Clean modular route controllers:
  - `upload_routes.py`: File ingestion endpoints (`/api/v1/upload`).
  - `processing_routes.py`: Job progress and telemetry polling (`/api/v1/processing/...`).
  - `document_routes.py`: Document lifecycle and status queries (`/api/v1/documents/...`).
  - `auth_routes.py`: Multi-tenant user login and token generation (`/api/v1/auth/...`).
  - `chat_routes.py`: Conversational agent orchestration (`/api/v1/chat`).
  - `ui_routes.py`: Serves dashboard views and agent topology.
  - `health_routes.py`: Kubernetes/Docker liveness and readiness probes (`/health/live`, `/health/ready`).
- **`security/`**: Access control, JWT tokens, malware scanner, tenant isolation.
- **`monitoring/`**: OpenTelemetry tracing, Prometheus metrics, structured logging.

## 🔗 How It Connects
- Serves the presentation layer from `frontend/`.
- Accesses persistence via `database/repositories/`.
- Dispatches execution tasks to `agents/agent_01_document_ingestion/`.

