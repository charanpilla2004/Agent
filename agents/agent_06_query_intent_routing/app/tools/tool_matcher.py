"""Module 9: Allowlisted Tool Matcher, Schema Validator & Permission Checker."""
from typing import Any, Dict, List, Optional

from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    DatabaseRequirement,
    DomainClassification,
)
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    ToolCandidate,
    ToolDefinition,
    ToolResolution,
)
from agents.agent_06_query_intent_routing.app.security.authorization_client import AuthorizationClient
from agents.agent_06_query_intent_routing.app.tools.tool_registry import ToolRegistry


class ToolMatcher:
    """Matches structured/API requirements to allowlisted tools with RBAC checks."""

    def __init__(self, registry: Optional[ToolRegistry] = None):
        self.registry = registry or ToolRegistry()

    def match(
        self,
        *,
        security_context: AuthenticatedContext,
        domain_res: DomainClassification,
        db_req: DatabaseRequirement,
        api_req: APIToolRequirement,
    ) -> ToolResolution:
        if not db_req.requires_database_query and not api_req.requires_api_call:
            return ToolResolution()

        candidates: List[ToolCandidate] = []
        eligible_ids: List[str] = []
        rejected_unauth: List[str] = []

        if db_req.requires_database_query:
            sql_args = {
                "entity": db_req.entity or "records",
                "operations": [op.value for op in db_req.operations],
                "filters": db_req.filters,
                "date_ranges": db_req.date_ranges,
                "group_by": db_req.group_by,
                "order_by": db_req.order_by,
                "limit": db_req.limit,
            }
            for tool in self.registry.list_tools():
                if tool.tool_kind != "SQL" or not tool.enabled_status:
                    continue
                score = self._score_sql_tool(tool, domain_res.domain.value, db_req)
                if score < 0.50:
                    continue
                authorized = AuthorizationClient.is_tool_authorized(security_context, tool.required_permissions)
                schema_ok = self._validate_schema(tool, sql_args)
                rej_reason = None if (authorized and schema_ok) else (
                    "UNAUTHORIZED_ROLE" if not authorized else "INVALID_TOOL_SCHEMA"
                )
                candidates.append(
                    ToolCandidate(
                        tool_id=tool.tool_id,
                        tool_name=tool.tool_name,
                        tool_kind="SQL",
                        execution_service=tool.execution_service,
                        authorized=authorized,
                        schema_valid=schema_ok,
                        confidence=round(score, 3),
                        extracted_arguments=sql_args,
                        rejection_reason=rej_reason,
                    )
                )
                if authorized and schema_ok:
                    eligible_ids.append(tool.tool_id)
                elif not authorized:
                    rejected_unauth.append(tool.tool_id)

        if api_req.requires_api_call:
            api_args = {
                "action_type": api_req.action_type or "fetch_live_status",
                "parameters": api_req.parameters,
            }
            for tool in self.registry.list_tools():
                if tool.tool_kind != "API" or not tool.enabled_status:
                    continue
                authorized = AuthorizationClient.is_tool_authorized(security_context, tool.required_permissions)
                schema_ok = self._validate_schema(tool, api_args)
                rej_reason = None if (authorized and schema_ok) else (
                    "UNAUTHORIZED_ROLE" if not authorized else "INVALID_TOOL_SCHEMA"
                )
                candidates.append(
                    ToolCandidate(
                        tool_id=tool.tool_id,
                        tool_name=tool.tool_name,
                        tool_kind="API",
                        execution_service=tool.execution_service,
                        authorized=authorized,
                        schema_valid=schema_ok,
                        confidence=0.86,
                        extracted_arguments=api_args,
                        rejection_reason=rej_reason,
                    )
                )
                if authorized and schema_ok:
                    eligible_ids.append(tool.tool_id)
                elif not authorized:
                    rejected_unauth.append(tool.tool_id)

        candidates.sort(key=lambda c: c.confidence, reverse=True)
        fallback_reason = None
        if (db_req.requires_database_query or api_req.requires_api_call) and not eligible_ids:
            fallback_reason = "TOOL_UNAUTHORIZED" if rejected_unauth else "NO_MATCHING_TOOL"

        return ToolResolution(
            eligible_tool_ids=eligible_ids,
            candidates=candidates,
            rejected_unauthorized_tools=rejected_unauth,
            fallback_reason=fallback_reason,
        )

    @staticmethod
    def _score_sql_tool(tool: ToolDefinition, domain_name: str, db_req: DatabaseRequirement) -> float:
        score = 0.0
        if db_req.required_tool_hint and tool.tool_id == db_req.required_tool_hint:
            score += 0.65
        if domain_name in tool.supported_domains:
            score += 0.25
        entity = (db_req.entity or "").lower()
        if entity == "employees" and "hr" in tool.tool_id:
            score += 0.30
        elif entity in {"revenue", "expenses"} and "finance" in tool.tool_id:
            score += 0.30
        elif entity in {"sales", "customers"} and "sales" in tool.tool_id:
            score += 0.30
        return min(0.98, score)

    @staticmethod
    def _validate_schema(tool: ToolDefinition, args: Dict[str, Any]) -> bool:
        required = tool.input_schema.get("required") or []
        return all(args.get(field) is not None and str(args.get(field)).strip() != "" for field in required)
