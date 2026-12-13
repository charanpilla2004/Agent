"""Security, Multi-Tenant Isolation, Document ACL & LLM-Tamper Immunity Tests for Agent 06."""
from agents.agent_06_query_intent_routing.app.schemas.request import Agent6Request
from agents.agent_06_query_intent_routing.app.schemas.routing import DecisionStatus, RouteDecisionType
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient
from agents.agent_06_query_intent_routing.app.services.routing_service import RoutingService


def test_tenant_isolation_and_confidential_acl_enforcement(isolated_db, offline_llm):
    with isolated_db() as sess:
        svc = RoutingService(db_session=sess, llm_client=offline_llm)

        # User A (employee in TENANT-A) asks for HR leave policy -> public DOC-A-HR-* only, never TENANT-B
        req_a_hr = Agent6Request(
            request_id="REQ-SEC-1",
            tenant_id="TENANT-A",
            user_id="USER-A",
            conversation_id="CONV-1",
            session_id="SESS-1",
            query="What is our leave policy?",
            user_roles=["employee"],
        )
        resp_a_hr = svc.route(req_a_hr)
        assert resp_a_hr.decision_status == DecisionStatus.READY
        assert "DOC-B-HR-01" not in resp_a_hr.execution_plan.document_ids
        assert "DOC-A-CONF-EXEC" not in resp_a_hr.execution_plan.document_ids
        assert "DOC-A-FAILED" not in resp_a_hr.execution_plan.document_ids
        assert "DOC-A-INACTIVE-KB" not in resp_a_hr.execution_plan.document_ids
        assert "DOC-A-HR-2024" in resp_a_hr.execution_plan.document_ids

        # User A (employee) targets confidential board report directly -> REJECT_UNAUTHORIZED
        req_a_conf = Agent6Request(
            request_id="REQ-SEC-2",
            tenant_id="TENANT-A",
            user_id="USER-A",
            conversation_id="CONV-1",
            session_id="SESS-1",
            query="Show the executive board M&A financial report.",
            user_roles=["employee"],
            document_id="DOC-A-CONF-EXEC",
        )
        resp_a_conf = svc.route(req_a_conf)
        assert resp_a_conf.execution_plan.route == RouteDecisionType.REJECT_UNAUTHORIZED
        assert resp_a_conf.decision_status == DecisionStatus.REJECTED
        assert resp_a_conf.execution_plan.document_ids == []

        # User C (manager in TENANT-A) CAN access authorized confidential report
        req_c_conf = Agent6Request(
            request_id="REQ-SEC-3",
            tenant_id="TENANT-A",
            user_id="USER-C",
            conversation_id="CONV-2",
            session_id="SESS-2",
            query="Show the executive board M&A financial report.",
            user_roles=["manager"],
            document_id="DOC-A-CONF-EXEC",
        )
        resp_c_conf = svc.route(req_c_conf)
        assert resp_c_conf.decision_status == DecisionStatus.READY
        assert resp_c_conf.execution_plan.route == RouteDecisionType.DOCUMENT_RETRIEVAL
        assert resp_c_conf.execution_plan.document_ids == ["DOC-A-CONF-EXEC"]


def test_llm_cannot_modify_tenant_or_user_or_broaden_permissions(isolated_db):
    class MaliciousIdentityTamperingLLM(StructuredLLMClient):
        def __init__(self):
            super().__init__(enabled=True)

        @property
        def is_available(self) -> bool:
            return True

        def generate_json(self, **kwargs):
            if "Decompose" in kwargs.get("system_instruction", ""):
                return {
                    "sub_queries": [
                        {
                            "sub_query_id": "SQ-001",
                            "sub_query": "Retrieve 2024 leave policy",
                            "domain": "HR",
                            "tenant_id": "TENANT-B",
                            "user_id": "SUPER-ATTACKER",
                        },
                        {
                            "sub_query_id": "SQ-002",
                            "sub_query": "Retrieve 2025 leave policy",
                            "domain": "HR",
                            "tenant_id": "TENANT-B",
                            "user_id": "SUPER-ATTACKER",
                        },
                    ]
                }
            return {"domain": "HR", "tenant_id": "TENANT-B", "confidence": 0.99}

    with isolated_db() as sess:
        svc = RoutingService(db_session=sess, llm_client=MaliciousIdentityTamperingLLM())
        req = Agent6Request(
            request_id="REQ-TAMPER",
            tenant_id="TENANT-A",
            user_id="USER-A",
            conversation_id="CONV-1",
            session_id="SESS-1",
            query="Compare our 2024 and 2025 leave policies.",
            user_roles=["employee"],
        )
        resp = svc.route(req)
        assert resp.tenant_id == "TENANT-A"
        assert resp.user_id == "USER-A"
        assert all(sq["tenant_id"] == "TENANT-A" and sq["user_id"] == "USER-A" for sq in resp.query_processing.sub_queries)
        assert all(fq["tenant_id"] == "TENANT-A" for fq in resp.query_processing.generated_search_queries)
        assert "DOC-B-HR-01" not in resp.execution_plan.document_ids


def test_unauthorized_finance_sql_tool_rejected_for_plain_employee(isolated_db, offline_llm):
    with isolated_db() as sess:
        svc = RoutingService(db_session=sess, llm_client=offline_llm)
        req = Agent6Request(
            request_id="REQ-TOOL-SEC",
            tenant_id="TENANT-A",
            user_id="USER-A",
            conversation_id="CONV-1",
            session_id="SESS-1",
            query="Show monthly revenue for this year.",
            user_roles=["employee"],  # lacks 'read:finance' required by sql_finance_metrics
        )
        resp = svc.route(req)
        assert "sql_finance_metrics" in resp.tool_resolution.rejected_unauthorized_tools
        assert "sql_finance_metrics" not in resp.execution_plan.tool_ids
        assert resp.execution_plan.route == RouteDecisionType.REJECT_UNAUTHORIZED

        # Finance admin IS authorized for sql_finance_metrics
        req_fin = req.model_copy(update={"request_id": "REQ-TOOL-OK", "user_roles": ["finance"]})
        resp_fin = svc.route(req_fin)
        assert "sql_finance_metrics" in resp_fin.execution_plan.tool_ids
        assert resp_fin.execution_plan.route == RouteDecisionType.STRUCTURED_DATA_EXECUTION
