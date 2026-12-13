"""Module 9: Configurable Allowlisted SQL & API Tool Registry (metadata only)."""
from typing import Dict, List, Optional

from agents.agent_06_query_intent_routing.app.schemas.routing import ToolDefinition


DEFAULT_ALLOWLISTED_TOOLS: List[ToolDefinition] = [
    ToolDefinition(
        tool_id="sql_hr_headcount",
        tool_name="HR Headcount & Directory SQL Tool",
        description="Read-only parameterized employee count, department grouping, and active status queries.",
        tool_kind="SQL",
        supported_domains=["HR", "OPERATIONS"],
        supported_operations=["SELECT", "COUNT", "GROUP_BY", "FILTER"],
        required_permissions=["read:public_metrics"],
        input_schema={
            "required": ["entity"],
            "optional": ["operations", "filters", "group_by", "date_ranges", "limit"],
        },
        execution_service="structured_hr_sql_executor",
        enabled_status=True,
    ),
    ToolDefinition(
        tool_id="sql_finance_metrics",
        tool_name="Finance Revenue & Expenses SQL Tool",
        description="Read-only parameterized revenue, expenses, monthly aggregation, and financial summary queries.",
        tool_kind="SQL",
        supported_domains=["FINANCE", "SALES", "PROCUREMENT"],
        supported_operations=["SELECT", "COUNT", "SUM", "AVG", "MIN", "MAX", "GROUP_BY", "ORDER_BY", "FILTER"],
        required_permissions=["read:finance"],
        input_schema={
            "required": ["entity"],
            "optional": ["operations", "filters", "group_by", "order_by", "date_ranges", "limit"],
        },
        execution_service="structured_finance_sql_executor",
        enabled_status=True,
    ),
    ToolDefinition(
        tool_id="sql_sales_analytics",
        tool_name="Sales Pipeline & Top Customers SQL Tool",
        description="Read-only customer ranking, sales leaderboard, and deal aggregation queries.",
        tool_kind="SQL",
        supported_domains=["SALES", "FINANCE", "CUSTOMER_SUPPORT"],
        supported_operations=["SELECT", "COUNT", "SUM", "AVG", "MAX", "MIN", "GROUP_BY", "ORDER_BY", "FILTER"],
        required_permissions=["read:public_metrics"],
        input_schema={
            "required": ["entity"],
            "optional": ["operations", "filters", "order_by", "date_ranges", "limit"],
        },
        execution_service="structured_sales_sql_executor",
        enabled_status=True,
    ),
    ToolDefinition(
        tool_id="api_ticketing_gateway",
        tool_name="Support & IT Ticketing API Tool",
        description="Allowlisted ticketing API action for creating or querying authorized support tickets.",
        tool_kind="API",
        supported_domains=["CUSTOMER_SUPPORT", "TECHNOLOGY", "OPERATIONS"],
        supported_operations=["create_support_ticket", "fetch_live_status"],
        required_permissions=["read:public_metrics"],
        input_schema={"required": ["action_type"], "optional": ["parameters"]},
        execution_service="ticketing_api_executor",
        enabled_status=True,
    ),
]


class ToolRegistry:
    """In-memory / extensible registry of allowlisted downstream execution tools."""

    def __init__(self, tools: Optional[List[ToolDefinition]] = None):
        self._tools: Dict[str, ToolDefinition] = {
            t.tool_id: t for t in (tools if tools is not None else DEFAULT_ALLOWLISTED_TOOLS)
        }

    def list_tools(self) -> List[ToolDefinition]:
        return list(self._tools.values())

    def get_tool(self, tool_id: str) -> Optional[ToolDefinition]:
        return self._tools.get(tool_id)

    def register_tool(self, tool: ToolDefinition) -> None:
        self._tools[tool.tool_id] = tool
