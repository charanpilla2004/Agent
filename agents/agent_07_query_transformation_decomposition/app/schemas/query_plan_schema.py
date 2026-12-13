"""Pydantic v2 Strategy Routing, Multi-Hop DAG, Constraints & Budget schemas."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_07_query_transformation_decomposition.app.core.constants import TechniqueState


class TechniqueRoutingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    technique: str
    state: TechniqueState
    reason: str = ""


class StrategyRoutingPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rewriting: TechniqueRoutingDecision
    expansion: TechniqueRoutingDecision
    multi_query: TechniqueRoutingDecision
    hyde: TechniqueRoutingDecision
    decomposition: TechniqueRoutingDecision
    multi_hop: TechniqueRoutingDecision
    followup_resolution: TechniqueRoutingDecision
    rag_fusion_prep: TechniqueRoutingDecision
    retrieval_mode: str = "Hybrid"
    conflict_notes: List[str] = Field(default_factory=list)


class MultiHopStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hop_id: str
    hop_order: int = Field(..., ge=1)
    query_id: str
    query_text: str
    dependencies: List[str] = Field(default_factory=list)
    expected_evidence: str = ""
    fallback_on_missing_evidence: str = "escalate_or_request_clarification"


class MultiHopPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required: bool = False
    steps: List[MultiHopStep] = Field(default_factory=list)
    execution_waves: List[List[str]] = Field(default_factory=list)
    dag_valid: bool = True
    cycle_detected: bool = False
    errors: List[str] = Field(default_factory=list)


class PreservedConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid")

    numbers: List[str] = Field(default_factory=list)
    dates: List[str] = Field(default_factory=list)
    negations: List[str] = Field(default_factory=list)
    conditions: List[str] = Field(default_factory=list)
    comparisons: List[str] = Field(default_factory=list)
    employee_types: List[str] = Field(default_factory=list)
    locations: List[str] = Field(default_factory=list)
    exact_identifiers: List[str] = Field(default_factory=list)


class QueryBudgetReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complexity_tier: str
    max_additional_variants: int
    max_subquestions: int
    max_hyde_passages: int
    max_retries: int
    generated_query_count: int = 0
    selected_query_count: int = 0
    discarded_by_budget_count: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    embedding_calls: int = 0
    estimated_cost_usd: float = 0.0
    execution_time_ms: float = 0.0
    budget_exhausted: bool = False


class ExecutionPlanContract(BaseModel):
    """Downstream-ready plan consumed by retrieval & fusion orchestration."""

    model_config = ConfigDict(extra="forbid")

    retrieval_mode: str = "Hybrid"
    top_k: int = 10
    knowledge_base_ids: List[str] = Field(default_factory=list)
    authorized_document_ids: List[str] = Field(default_factory=list)
    rag_fusion_ready: bool = False
    rag_fusion_query_ids: List[str] = Field(default_factory=list)
    retrieval_query_ids: List[str] = Field(default_factory=list)
    execution_waves: List[List[str]] = Field(default_factory=list)
    hyde_ready: bool = False
    hyde_passage_ids: List[str] = Field(default_factory=list)
    strategy_routing: StrategyRoutingPlan
    multi_hop_plan: MultiHopPlan
    coverage_verified: bool = True
    duplicate_queries_removed: int = 0
