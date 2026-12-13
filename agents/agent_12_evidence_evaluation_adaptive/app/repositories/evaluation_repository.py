"""Repository for Idempotent Agent 12 Evaluation Audit & Checkpoint Persistence (SQLite/PostgreSQL)."""
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from database.connection import SyncSessionLocal
from database.models import Agent12EvaluationRecordModel
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import Agent12EvaluateResponse


class EvaluationRepository:
    """Persists & queries structured evaluation records scoped strictly by tenant_id without raw text leakage."""

    @staticmethod
    def save_evaluation(
        *,
        response: Agent12EvaluateResponse,
        evidence_ids: List[str],
        retry_history: Optional[List[Dict[str, Any]]] = None,
        checkpoint_state: Optional[Dict[str, Any]] = None,
        db_session: Optional[Session] = None,
    ) -> Agent12EvaluationRecordModel:
        own = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            existing = (
                db.query(Agent12EvaluationRecordModel)
                .filter(
                    Agent12EvaluationRecordModel.tenant_id == response.tenant_id,
                    Agent12EvaluationRecordModel.request_id == response.request_id,
                    Agent12EvaluationRecordModel.retrieval_round == response.retrieval_round,
                )
                .first()
            )
            cov_dict = {
                "total_required": response.coverage.total_required_components,
                "supported_required": response.coverage.supported_required_components,
                "unweighted": response.coverage.unweighted_coverage,
                "weighted": response.coverage.weighted_coverage,
                "critical_missing": list(response.coverage.critical_components_missing),
            }
            cont_list = [
                {
                    "contradiction_id": r.contradiction_id,
                    "chunk_id_a": r.chunk_id_a,
                    "chunk_id_b": r.chunk_id_b,
                    "topic_key": r.topic_key,
                    "severity": r.severity.value,
                    "resolution_status": r.resolution_status.value,
                    "winning_chunk_id": r.winning_chunk_id,
                }
                for r in response.contradictions.records
            ]
            ref_dict = response.reflection_signals.model_dump()
            act_dict = response.adaptive_action.model_dump()
            sel_ids = [s.chunk_id for s in response.selected_evidence]
            pol_dict = {
                "schema_version": response.schema_version,
                "policy_version": response.policy_version,
            }

            if existing is not None:
                existing.decision = response.decision.value
                existing.crag_label = response.crag_label.value
                existing.checkpoint_id = response.checkpoint_id
                existing.overall_sufficiency_score = response.sufficiency.overall_score
                existing.relevance_score = response.sufficiency.relevance_score
                existing.coverage_score = response.sufficiency.coverage_score
                existing.authority_score = response.sufficiency.authority_score
                existing.freshness_score = response.sufficiency.freshness_score
                existing.diversity_score = response.sufficiency.diversity_score
                existing.contradiction_count = response.contradictions.total_contradictions
                existing.unresolved_critical_contradictions = response.contradictions.unresolved_critical_count
                existing.evidence_ids = list(evidence_ids)
                existing.selected_evidence_ids = sel_ids
                existing.component_coverage = cov_dict
                existing.contradiction_records = cont_list
                existing.reflection_signals = ref_dict
                existing.adaptive_action = act_dict
                existing.retry_history = list(retry_history or [])
                existing.policy_versions = pol_dict
                existing.hard_gates_triggered = list(response.sufficiency.hard_gates_triggered)
                existing.checkpoint_state = checkpoint_state
                existing.duration_ms = response.metrics.latency_ms
                record = existing
            else:
                record = Agent12EvaluationRecordModel(
                    evaluation_id=response.evaluation_id,
                    request_id=response.request_id,
                    tenant_id=response.tenant_id,
                    user_id=response.user_id,
                    conversation_id=response.conversation_id,
                    trace_id=response.trace_id,
                    retrieval_round=response.retrieval_round,
                    checkpoint_id=response.checkpoint_id,
                    decision=response.decision.value,
                    crag_label=response.crag_label.value,
                    overall_sufficiency_score=response.sufficiency.overall_score,
                    relevance_score=response.sufficiency.relevance_score,
                    coverage_score=response.sufficiency.coverage_score,
                    authority_score=response.sufficiency.authority_score,
                    freshness_score=response.sufficiency.freshness_score,
                    diversity_score=response.sufficiency.diversity_score,
                    contradiction_count=response.contradictions.total_contradictions,
                    unresolved_critical_contradictions=response.contradictions.unresolved_critical_count,
                    evidence_ids=list(evidence_ids),
                    selected_evidence_ids=sel_ids,
                    component_coverage=cov_dict,
                    contradiction_records=cont_list,
                    reflection_signals=ref_dict,
                    adaptive_action=act_dict,
                    retry_history=list(retry_history or []),
                    policy_versions=pol_dict,
                    hard_gates_triggered=list(response.sufficiency.hard_gates_triggered),
                    checkpoint_state=checkpoint_state,
                    duration_ms=response.metrics.latency_ms,
                )
                db.add(record)

            db.commit()
            db.refresh(record)
            return record
        except Exception:
            db.rollback()
            raise
        finally:
            if own:
                db.close()

    @staticmethod
    def get_by_request(
        *,
        tenant_id: str,
        request_id: str,
        db_session: Optional[Session] = None,
    ) -> List[Agent12EvaluationRecordModel]:
        own = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            return (
                db.query(Agent12EvaluationRecordModel)
                .filter(
                    Agent12EvaluationRecordModel.tenant_id == tenant_id,
                    Agent12EvaluationRecordModel.request_id == request_id,
                )
                .order_by(Agent12EvaluationRecordModel.retrieval_round.asc())
                .all()
            )
        finally:
            if own:
                db.close()

    @staticmethod
    def get_checkpoint_state(
        *,
        tenant_id: str,
        checkpoint_id: str,
        db_session: Optional[Session] = None,
    ) -> Optional[Dict[str, Any]]:
        own = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            row = (
                db.query(Agent12EvaluationRecordModel)
                .filter(
                    Agent12EvaluationRecordModel.tenant_id == tenant_id,
                    Agent12EvaluationRecordModel.checkpoint_id == checkpoint_id,
                )
                .order_by(Agent12EvaluationRecordModel.retrieval_round.desc())
                .first()
            )
            return dict(row.checkpoint_state) if (row and row.checkpoint_state) else None
        finally:
            if own:
                db.close()
