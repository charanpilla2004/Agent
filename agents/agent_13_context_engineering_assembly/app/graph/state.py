"""Typed LangGraph State Definition for Agent 13 Context Engineering & Assembly."""
from typing import Any, Dict, List, Optional, TypedDict
from sqlalchemy.orm import Session

from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    ConflictGroupRecord,
    ExceptionRelationRecord,
    PropositionRecord,
    RaptorContextSummaryRecord,
    TokenBudgetBreakdown,
    WorkingEvidence,
)
from agents.agent_13_context_engineering_assembly.app.schemas.input_schema import Agent13AssembleRequest
from agents.agent_13_context_engineering_assembly.app.schemas.output_schema import (
    Agent13ContextPackage,
    ContextPackageStatus,
    ContextValidationFlags,
)
from agents.agent_13_context_engineering_assembly.app.services.token_budgeter import TokenBudgetManager


class Agent13GraphState(TypedDict, total=False):
    request: Agent13AssembleRequest
    verified_tenant_id: Optional[str]
    db_session: Optional[Session]
    context_id: str
    trace_id: str
    start_ts: float

    # Flow control & diagnostics
    terminal_status: Optional[ContextPackageStatus]
    warnings: List[str]
    audit_trail: List[Dict[str, Any]]
    node_timings_ms: Dict[str, float]

    # Pipeline artifacts
    working_evidence: List[WorkingEvidence]
    rejected_security_ids: List[str]
    parent_expansions_count: int
    neighbor_expansions_count: int
    exact_dedup_count: int
    near_dup_consolidated_count: int
    exception_relations: List[ExceptionRelationRecord]
    conflict_groups: List[ConflictGroupRecord]

    budget_manager: TokenBudgetManager
    budget_breakdown: Optional[TokenBudgetBreakdown]
    compressed_count: int
    compression_fallback_count: int
    propositions: List[PropositionRecord]
    raptor_summaries: List[RaptorContextSummaryRecord]

    validation_flags: ContextValidationFlags
    output_package: Optional[Agent13ContextPackage]
