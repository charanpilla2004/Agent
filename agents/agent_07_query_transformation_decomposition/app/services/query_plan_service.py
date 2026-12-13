"""Query Plan & Relationship Graph Builder Service for Agent 7."""
from typing import Dict, List

from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    LifecycleStatus,
    TechniqueState,
    TransformationMethod,
)
from agents.agent_07_query_transformation_decomposition.app.planners.dependency_builder import (
    TransformationDependencyBuilder,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    Agent7TransformRequest,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_plan_schema import (
    ExecutionPlanContract,
    MultiHopPlan,
    StrategyRoutingPlan,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    HyDEPassageRecord,
    QueryRelationshipEdge,
    TransformedQueryRecord,
)


class QueryPlanService:
    """Constructs the final ExecutionPlanContract and lineage edges from validated queries."""

    @staticmethod
    def build_relationships(
        queries: List[TransformedQueryRecord],
        hyde_passages: List[HyDEPassageRecord],
    ) -> List[QueryRelationshipEdge]:
        edges: List[QueryRelationshipEdge] = []
        for q in queries:
            if q.transformation_method != TransformationMethod.ORIGINAL:
                edges.append(
                    QueryRelationshipEdge(
                        parent_query_id=q.parent_query_id,
                        child_query_id=q.query_id,
                        relationship=q.transformation_method,
                    )
                )
            for dep_id in q.dependencies:
                edges.append(
                    QueryRelationshipEdge(
                        parent_query_id=dep_id,
                        child_query_id=q.query_id,
                        relationship=q.transformation_method,
                        dependency_only=True,
                    )
                )
        for hp in hyde_passages:
            edges.append(
                QueryRelationshipEdge(
                    parent_query_id=hp.parent_query_id,
                    child_query_id=hp.passage_id,
                    relationship=TransformationMethod.HYDE,
                )
            )
        return edges

    @staticmethod
    def build_execution_plan(
        *,
        request: Agent7TransformRequest,
        strategy: StrategyRoutingPlan,
        queries: List[TransformedQueryRecord],
        hyde_passages: List[HyDEPassageRecord],
        multi_hop_plan: MultiHopPlan,
        coverage_verified: bool,
        duplicates_removed: int,
    ) -> tuple[ExecutionPlanContract, Dict[str, List[str]]]:
        retrieval_enabled = [
            q for q in queries
            if q.retrieval_enabled and q.validation_status != LifecycleStatus.FAILED
        ]
        retrieval_ids = [q.query_id for q in retrieval_enabled]
        fusion_ids = [
            q.query_id
            for q in retrieval_enabled
            if q.transformation_method in {
                TransformationMethod.ORIGINAL,
                TransformationMethod.MULTI_QUERY,
                TransformationMethod.REWRITTEN,
                TransformationMethod.EXPANDED,
                TransformationMethod.FOLLOWUP_RESOLVED,
            }
        ]
        rag_fusion_ready = (
            strategy.rag_fusion_prep.state in {TechniqueState.REQUIRED, TechniqueState.ELIGIBLE, TechniqueState.EXECUTED}
            and len(fusion_ids) > 1
        )

        waves, dep_map, _, _, _ = TransformationDependencyBuilder.build_waves(
            queries=retrieval_enabled,
            hop_steps=multi_hop_plan.steps if multi_hop_plan.required else None,
        )

        plan = ExecutionPlanContract(
            retrieval_mode=request.retrieval_preferences.mode,
            top_k=request.retrieval_preferences.top_k,
            knowledge_base_ids=list(request.retrieval_preferences.knowledge_base_ids),
            authorized_document_ids=list(request.retrieval_preferences.authorized_document_ids),
            rag_fusion_ready=rag_fusion_ready,
            rag_fusion_query_ids=fusion_ids if rag_fusion_ready else [],
            retrieval_query_ids=retrieval_ids,
            execution_waves=waves or ([retrieval_ids] if retrieval_ids else []),
            hyde_ready=len(hyde_passages) > 0,
            hyde_passage_ids=[hp.passage_id for hp in hyde_passages],
            strategy_routing=strategy,
            multi_hop_plan=multi_hop_plan,
            coverage_verified=coverage_verified,
            duplicate_queries_removed=duplicates_removed,
        )
        return plan, dep_map
