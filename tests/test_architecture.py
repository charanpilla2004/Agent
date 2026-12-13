"""Architecture verification tests checking separation of Frontend, Backend, Database, and Agents."""
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from backend.main import app
from database.connection import SQLITE_DB_PATH, sync_engine
from database.models import Base, DocumentModel, ElementModel, JobModel, UserModel
from agents.agent_01_document_ingestion.core.file_validator import FileValidator
from agents.agent_02_document_cleaning_enrichment.interface import Agent02Interface
from agents.agent_03_intelligent_chunking.interface import Agent03Interface
from agents.agent_04_indexing_embedding.interface import Agent04Interface


class TestArchitectureSeparation(unittest.TestCase):
    """Verifies that all separate layers exist, are isolated, and connect seamlessly."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_frontend_layer_exists_and_connected(self):
        """Frontend is in its own directory and served directly by backend."""
        frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
        self.assertTrue(frontend_dir.exists(), "frontend/ directory must exist")
        self.assertTrue((frontend_dir / "index.html").exists(), "frontend/index.html must exist")
        self.assertTrue((frontend_dir / "login.html").exists(), "frontend/login.html must exist")

        # Backend serves frontend correctly
        resp_root = self.client.get("/")
        self.assertEqual(resp_root.status_code, 200)
        self.assertIn("Agent 01: Ingestion", resp_root.text)

        resp_login = self.client.get("/login")
        self.assertEqual(resp_login.status_code, 200)
        self.assertIn("Multi-Agent RAG", resp_login.text)

    def test_02_database_layer_exists_and_connected(self):
        """Database has its own connection, models, and repositories."""
        database_dir = Path(__file__).resolve().parent.parent / "database"
        self.assertTrue(database_dir.exists(), "database/ directory must exist")
        self.assertTrue((database_dir / "connection.py").exists(), "database/connection.py must exist")
        self.assertTrue((database_dir / "models.py").exists(), "database/models.py must exist")

        # Verify tables can be verified through sync_engine
        self.assertTrue(sync_engine is not None)
        self.assertIn("documents", Base.metadata.tables)
        self.assertIn("document_elements", Base.metadata.tables)
        self.assertIn("users", Base.metadata.tables)

    def test_03_agents_layer_exists_and_connected(self):
        """Agents live in separate folders and provide explicit interfaces."""
        agents_dir = Path(__file__).resolve().parent.parent / "agents"
        self.assertTrue(agents_dir.exists(), "agents/ directory must exist")
        self.assertTrue((agents_dir / "agent_01_document_ingestion").exists())
        self.assertTrue((agents_dir / "agent_02_document_cleaning_enrichment").exists())
        self.assertTrue((agents_dir / "agent_03_intelligent_chunking").exists())
        self.assertTrue((agents_dir / "agent_04_indexing_embedding").exists())

        # Agent 01 Validator executes cleanly
        validator = FileValidator()
        self.assertIsNotNone(validator)

        # Agent 02, 03 & 04 interfaces are loaded
        self.assertTrue(hasattr(Agent02Interface, "handle_document_ingestion_completed"))
        self.assertTrue(hasattr(Agent03Interface, "process_enriched_document"))
        self.assertTrue(hasattr(Agent04Interface, "index_chunks"))

    def test_04_backend_api_and_metadata_endpoint(self):
        """Backend serves API info with connected agents and database status."""
        resp = self.client.get("/api/v1/info")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "online")
        self.assertIn("agent_01_document_ingestion", data["agents"])
        self.assertTrue("agent_02_document_cleaning_enrichment" in data["agents"] or "agent_02_chunking_enrichment" in data["agents"])


if __name__ == "__main__":
    unittest.main()
