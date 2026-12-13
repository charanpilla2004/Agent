# Database Layer

This directory isolates the database engines, ORM models, migrations, and repository access objects.

## 📁 File Structure
- **`connection.py`**: Resilient engine and session management. Automatically connects to SQLite (`storage_data/ingestion.db`) or PostgreSQL.
- **`models.py`**: Declarative SQLAlchemy models:
  - `DocumentModel`: File catalog, hashes, versions, MIME types, processing status, and raw/manifest disk paths.
  - `ElementModel`: Extracted canonical chunks, paragraphs, tables, bounding boxes, reading order index.
  - `PageModel`: Page layout classification, scanned vs digital detection, dimensions.
  - `JobModel`: 7-stage processing lifecycle telemetry and stage execution latencies.
  - `UserModel`: Multi-tenant user credentials, roles, and password hashes.
- **`repositories/`**: Domain Data Access Object (DAO) pattern isolating SQL operations from business logic.
- **`scripts/`**: Schema creation and health verification scripts.

## 🔗 Connection to Other Components
- **Backend**: API route handlers inject `get_db_session` from `database.connection`.
- **Agents**: Agent pipelines write extracted elements and manifests through `database.repositories`.
- **Physical Storage**: SQLite database file is located at `storage_data/ingestion.db`.

