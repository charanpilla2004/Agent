"""End-to-End Agent 13 Context Engineering & Assembly Orchestration Service."""
import time
import uuid
from typing import Optional
from sqlalchemy.orm import Session

from agents.agent_13_context_engineering_assembly.app.config.settings import settings
from agents.agent_13_context_engineering_assembly.app.graph.workflow import build_agent13_workflow
from agents.agent_13_context_engineering_assembly.app.monitoring.logger import log_context_audit
from agents.agent_13_context_engineering_assembly.app.monitoring.metrics import metrics_recorder
from agents.agent_13_context_engineering_assembly.app.monitoring.tracing import resolve_trace_id, start_otel_span
from agents.agent_13_context_engineering_assembly.app.repositories.context_repository import ContextRepository
from agents.agent_13_context_engineering_assembly.app.schemas.input_schema import Agent13AssembleRequest
from agents.agent_13_context_engineering_assembly.app.schemas.output_schema import Agent13ContextPackage


class ContextAssemblyService:
    """Thread-safe service running Agent 13's 19-node workflow with DB persistence, metrics & tracing."""

    def __init__(self, *, persist_to_db: bool = True) -> None:
        self.persist_to_db = persist_to_db
        self.workflow = build_agent13_workflow()

    def assemble(
        self,
        request: Agent13AssembleRequest,
        *,
        verified_tenant_id: Optional[str] = None,
        db_session: Optional[Session] = None,
        persist: Optional[bool] = None,
    ) -> Agent13ContextPackage:
        t0 = time.perf_counter()
        trace_id = resolve_trace_id(request.trace_id)
        context_id = f"CTX-{uuid.uuid4().hex[:12].upper()}"

        with start_otel_span(
            "agent_13.context_assembly",
            attributes={
                "request_id": request.request_id,
                "tenant_id": request.tenant_id,
                "generation_model": request.generation_model,
                "input_evidence_count": len(request.approved_evidence),
            },
        ):
            final_state = self.workflow.invoke(
                {
                    "request": request,
                    "verified_tenant_id": verified_tenant_id,
                    "db_session": db_session,
                    "context_id": context_id,
                    "trace_id": trace_id,
                    "start_ts": t0,
                }
            )

        pkg: Agent13ContextPackage = final_state["output_package"]
        should_persist = self.persist_to_db if persist is None else persist
        if should_persist:
            for attempt in range(max(1, settings.MAX_DB_RETRIES)):
                try:
                    ContextRepository.save_context(
                        package=pkg,
                        generation_model=request.generation_model,
                        db_session=db_session,
                    )
                    break
                except Exception:
                    if attempt + 1 >= settings.MAX_DB_RETRIES:
                        break
                    time.sleep(0.02 * (2 ** attempt))

        stats = pkg.context_statistics
        metrics_recorder.record(
            tenant_id=pkg.tenant_id,
            status=pkg.status.value,
            deduplicated=stats.deduplicated_count + stats.near_duplicate_consolidated_count,
            compressed=stats.compressed_count,
            utilization=stats.budget_utilization_ratio,
            security_violations=len(final_state.get("rejected_security_ids") or []),
            latency_ms=stats.latency_ms,
        )
        log_context_audit(
            request_id=pkg.request_id,
            context_id=pkg.context_id,
            trace_id=pkg.trace_id,
            tenant_id=pkg.tenant_id,
            status=pkg.status.value,
            input_count=stats.input_evidence_count,
            final_count=stats.final_evidence_count,
            conflict_count=len(pkg.conflicts),
            total_tokens=stats.total_tokens,
            token_budget=stats.token_budget,
            latency_ms=stats.latency_ms,
        )
        return pkg
