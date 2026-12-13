"""Test suite runner executing unit, integration, and security tests."""
import os
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from multi_agent_rag.services.agent_01_document_ingestion.tests.unit.test_validator import *
from multi_agent_rag.services.agent_01_document_ingestion.tests.unit.test_analyzer import *
from multi_agent_rag.services.agent_01_document_ingestion.tests.unit.test_normalizer import *
from multi_agent_rag.services.agent_01_document_ingestion.tests.unit.test_extractors import *
from multi_agent_rag.services.agent_01_document_ingestion.tests.security.test_security import *
from multi_agent_rag.services.agent_01_document_ingestion.tests.performance.test_performance import *
from multi_agent_rag.services.agent_01_document_ingestion.tests.integration.test_pipeline_integration import *
from multi_agent_rag.services.agent_01_document_ingestion.tests.integration.test_api_routes import *


class StandaloneTestSuite(unittest.TestCase):
    def test_01_validator_rejects_empty(self):
        test_validator_rejects_empty_file()

    def test_02_validator_rejects_unsupported(self):
        test_validator_rejects_unsupported_extension()

    def test_03_validator_accepts_valid_pdf(self):
        test_validator_accepts_valid_pdf()

    def test_04_analyzer_image(self):
        test_analyze_image()

    def test_05_analyzer_office(self):
        test_analyze_office_doc()

    def test_06_normalizer(self):
        test_normalizer_cleans_and_orders()

    def test_07_csv_extractor(self):
        test_csv_extractor()

    def test_08_html_extractor(self):
        test_html_extractor()

    def test_09_malware_scanner(self):
        test_malware_scanner_rejects_executable()

    def test_10_tenant_isolation(self):
        test_tenant_isolation_prevents_unauthorized_cross_tenant_access()

    def test_11_processing_limits(self):
        test_processing_limits_enforces_max_size()

    def test_12_normalization_performance(self):
        test_normalization_performance()

    def test_13_orchestrator_pipeline_end_to_end(self):
        test_orchestrator_pipeline_end_to_end()

    def test_14_health_endpoint(self):
        test_health_check_endpoint()

    def test_15_metrics_endpoint(self):
        test_metrics_endpoint()

    def test_16_upload_endpoint(self):
        test_upload_endpoint()

    def test_17_ui_and_topology(self):
        test_ui_and_topology_endpoints()


if __name__ == "__main__":
    unittest.main(verbosity=2)

