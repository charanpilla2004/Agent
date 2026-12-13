"""Top-Level Async Grounded Generation, Streaming & Observability Service for Agent 14."""
import asyncio
from typing import AsyncIterator, Dict, Optional
from sqlalchemy.orm import Session

from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.core.generation_engine import GenerationEngine
from agents.agent_14_grounded_answer_generation.app.core.generation_orchestrator import (
    Agent14WorkflowOrchestrator,
)
from agents.agent_14_grounded_answer_generation.app.generation.streaming_generator import StreamingGenerator
from agents.agent_14_grounded_answer_generation.app.models.request_models import Agent14GenerateRequest
from agents.agent_14_grounded_answer_generation.app.models.response_models import Agent14GenerateResponse
from agents.agent_14_grounded_answer_generation.app.observability.audit_logger import log_generation_audit_record
from agents.agent_14_grounded_answer_generation.app.observability.generation_logger import log_generation_event
from agents.agent_14_grounded_answer_generation.app.observability.metrics import metrics_recorder
from agents.agent_14_grounded_answer_generation.app.observability.tracing import resolve_trace_id, start_otel_span
from agents.agent_14_grounded_answer_generation.app.prompts.prompt_registry import prompt_registry
from agents.agent_14_grounded_answer_generation.app.providers.provider_factory import ProviderFactory
from agents.agent_14_grounded_answer_generation.app.services.persistence_service import (
    GenerationPersistenceService,
)


class GroundedGenerationService:
    """Async coordinator executing Agent 14 workflows, SSE streams, telemetry & persistence."""

    def __init__(
        self,
        *,
        factory: Optional[ProviderFactory] = None,
        persist_to_db: bool = True,
    ) -> None:
        self.factory = factory or ProviderFactory()
        self.engine = GenerationEngine(factory=self.factory)
        self.orchestrator = Agent14WorkflowOrchestrator(engine=self.engine)
        self.persist_to_db = persist_to_db

    async def generate(
        self,
        request: Agent14GenerateRequest,
        *,
        verified_tenant_id: Optional[str] = None,
        db_session: Optional[Session] = None,
        persist: Optional[bool] = None,
    ) -> Agent14GenerateResponse:
        trace_id = resolve_trace_id(request.trace_id)

        with start_otel_span(
            "agent_14.grounded_generation",
            attributes={
                "request_id": request.request_id,
                "tenant_id": request.tenant_id,
                "context_package_id": request.context_package_id,
                "evidence_count": len(request.evidence),
            },
        ):
            final_state = await self.orchestrator.run(
                request=request,
                verified_tenant_id=verified_tenant_id,
                trace_id=trace_id,
            )

        resp: Agent14GenerateResponse = final_state["output_response"]
        strategy = str(final_state.get("strategy_profile") or "factual_qa")
        attempts = list(final_state.get("attempts") or [])
        prov_name = resp.model_metadata.provider if resp.model_metadata else "none"
        model_name = resp.model_metadata.model if resp.model_metadata else "extractive_or_abstain"

        should_persist = self.persist_to_db if persist is None else persist
        if should_persist:
            try:
                tpl_id = prompt_registry.get(strategy).spec.template_id
                GenerationPersistenceService.save_generation(
                    response=resp,
                    strategy=strategy,
                    template_id=tpl_id,
                    attempts=attempts,
                    conversation_id=request.conversation_id,
                    db_session=db_session,
                )
            except Exception:
                pass

        val = resp.validation_results
        latency_ms = float((resp.generation_metadata or {}).get("latency_ms", 0.0) or 0.0)
        metrics_recorder.record(
            tenant_id=resp.tenant_id,
            provider=prov_name,
            status=resp.status.value,
            retries=int(final_state.get("retries_count", 0)),
            fallback_used=bool(final_state.get("fallback_used", False)),
            grounding_failed=(not val.grounding_passed and resp.status.value != "INSUFFICIENT_EVIDENCE"),
            citation_failed=(not val.citations_passed and resp.status.value != "INSUFFICIENT_EVIDENCE"),
            latency_ms=latency_ms,
        )
        log_generation_event(
            request_id=resp.request_id,
            tenant_id=resp.tenant_id,
            trace_id=resp.trace_id,
            provider=prov_name,
            model=model_name,
            status=resp.status.value,
            grounding_score=val.grounding_score,
            citation_coverage=val.citation_coverage_ratio,
            retry_count=int(final_state.get("retries_count", 0)),
            fallback_used=bool(final_state.get("fallback_used", False)),
            latency_ms=latency_ms,
        )
        log_generation_audit_record(
            request_id=resp.request_id,
            tenant_id=resp.tenant_id,
            user_id=resp.user_id,
            context_package_id=resp.context_package_id,
            provider=prov_name,
            model=model_name,
            prompt_version=resp.prompt_version,
            prompt_hash=resp.prompt_hash,
            status=resp.status.value,
            validation_passed=(val.grounding_passed and val.citations_passed and val.safety_passed),
            trace_id=resp.trace_id,
        )
        return resp

    async def generate_stream(
        self,
        request: Agent14GenerateRequest,
        *,
        verified_tenant_id: Optional[str] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[str]:
        trace_id = resolve_trace_id(request.trace_id)
        validated_mode = request.generation_config.validated_streaming

        async def _run_validated() -> Agent14GenerateResponse:
            return await self.generate(
                request,
                verified_tenant_id=verified_tenant_id,
                persist=self.persist_to_db,
            )

        async for evt in StreamingGenerator.stream_response(
            request_id=request.request_id,
            trace_id=trace_id,
            validated_mode=validated_mode,
            run_validated_fn=_run_validated,
            cancel_event=cancel_event,
            heartbeat_seconds=settings.STREAM_HEARTBEAT_SECONDS,
        ):
            if "generation_cancelled" in evt:
                metrics_recorder.record_stream_interruption()
            yield evt

    async def providers_health(self) -> Dict[str, dict]:
        out: Dict[str, dict] = {}
        for pname in self.factory.available_provider_names():
            prov = self.factory.get_provider(pname)
            h = await prov.health_check()
            h["circuit_breaker_open"] = self.engine.circuit_breaker.is_open(pname)
            out[pname] = h
        return out
