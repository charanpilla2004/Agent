"""Repository persisting Agent 7 query history & lineage in existing SQLite/PostgreSQL DB."""
from typing import Any, Dict, List, Optional
from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from agents.agent_07_query_transformation_decomposition.app.schemas.output_schema import (
    Agent7RequestHistoryResponse,
    Agent7Response,
)
from database.models import Agent7QueryLineageModel, Agent7TransformationRequestModel


class QueryHistoryRepository:
    """Persists transformation requests and query lineage cleanly in existing database."""

    def __init__(self, db_session: Session):
        self.db = db_session

    def save_transformation(self, response: Agent7Response) -> None:
        existing = self.db.get(Agent7TransformationRequestModel, response.request_id)
        if existing is None:
            req_row = Agent7TransformationRequestModel(
                request_id=response.request_id,
                tenant_id=response.tenant_id,
                user_id=response.user_id,
                conversation_id=response.conversation_id,
                original_query=response.original_query,
                resolved_query=response.resolved_query,
                primary_intent=response.query_analysis.intent.primary_intent.value,
                complexity_level=response.query_analysis.complexity.level.value,
                status=response.status,
                budget_summary=response.budget.model_dump(mode="json"),
                execution_plan_json=response.execution_plan.model_dump(mode="json"),
                errors=list(response.errors),
                processing_duration_ms=float(response.budget.execution_time_ms),
            )
            self.db.add(req_row)
        else:
            existing.status = response.status
            existing.resolved_query = response.resolved_query
            existing.budget_summary = response.budget.model_dump(mode="json")
            existing.execution_plan_json = response.execution_plan.model_dump(mode="json")
            existing.errors = list(response.errors)

        for q in response.queries:
            lin = Agent7QueryLineageModel(
                query_id=q.query_id,
                request_id=response.request_id,
                tenant_id=response.tenant_id,
                original_query_id=q.original_query_id,
                parent_query_id=q.parent_query_id,
                transformation_method=q.transformation_method.value,
                query_type=q.query_type.value,
                query_text=q.query_text,
                dependencies=list(q.dependencies),
                validation_status=q.validation_status.value,
                execution_status=q.execution_status.value,
                model_version=q.model_version,
                prompt_version=q.prompt_version,
            )
            self.db.add(lin)

        self.db.commit()

    def get_authorized_request_history(
        self,
        *,
        request_id: str,
        tenant_id: str,
        user_id: str,
        role: str = "user",
    ) -> Optional[Agent7RequestHistoryResponse]:
        req_row = self.db.scalar(
            select(Agent7TransformationRequestModel).where(
                and_(
                    Agent7TransformationRequestModel.request_id == request_id,
                    Agent7TransformationRequestModel.tenant_id == tenant_id,
                )
            )
        )
        if req_row is None:
            return None

        if role not in {"admin", "super_admin"} and str(req_row.user_id) != user_id:
            return None

        lineage_rows = list(
            self.db.scalars(
                select(Agent7QueryLineageModel)
                .where(
                    and_(
                        Agent7QueryLineageModel.request_id == request_id,
                        Agent7QueryLineageModel.tenant_id == tenant_id,
                    )
                )
                .order_by(Agent7QueryLineageModel.id.asc())
            ).all()
        )
        lineage_list: List[Dict[str, Any]] = [
            {
                "query_id": lr.query_id,
                "original_query_id": lr.original_query_id,
                "parent_query_id": lr.parent_query_id,
                "transformation_method": lr.transformation_method,
                "query_type": lr.query_type,
                "dependencies": list(lr.dependencies or []),
                "validation_status": lr.validation_status,
                "execution_status": lr.execution_status,
                "model_version": lr.model_version,
                "prompt_version": lr.prompt_version,
            }
            for lr in lineage_rows
        ]
        return Agent7RequestHistoryResponse(
            request_id=req_row.request_id,
            tenant_id=req_row.tenant_id,
            conversation_id=req_row.conversation_id,
            status=req_row.status,
            primary_intent=req_row.primary_intent,
            complexity_level=req_row.complexity_level,
            query_count=len(lineage_list),
            budget_summary=dict(req_row.budget_summary or {}),
            lineage=lineage_list,
            processing_duration_ms=float(req_row.processing_duration_ms or 0.0),
            created_at=req_row.created_at.isoformat() if req_row.created_at else None,
        )
