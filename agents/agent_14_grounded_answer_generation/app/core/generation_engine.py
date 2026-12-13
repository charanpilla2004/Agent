"""Async Provider Execution Engine with Retry, Timeout, Circuit Breaker & Fallback Chain."""
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agents.agent_14_grounded_answer_generation.app.config import TASK_PROFILES, settings
from agents.agent_14_grounded_answer_generation.app.context.token_budget_manager import (
    GenerationTokenBudgetManager,
)
from agents.agent_14_grounded_answer_generation.app.exceptions import (
    Agent14Error,
    Agent14ProviderError,
)
from agents.agent_14_grounded_answer_generation.app.generation.structured_output_generator import (
    JSON_OUTPUT_SCHEMA,
)
from agents.agent_14_grounded_answer_generation.app.models.request_models import Agent14GenerateRequest
from agents.agent_14_grounded_answer_generation.app.observability.metrics import metrics_recorder
from agents.agent_14_grounded_answer_generation.app.providers.base import (
    NormalizedProviderResponse,
    NormalizedTokenUsage,
    ProviderMessage,
)
from agents.agent_14_grounded_answer_generation.app.providers.provider_factory import ProviderFactory
from agents.agent_14_grounded_answer_generation.app.reliability.circuit_breaker import ProviderCircuitBreaker
from agents.agent_14_grounded_answer_generation.app.reliability.fallback_manager import FallbackManager
from agents.agent_14_grounded_answer_generation.app.reliability.retry_manager import RetryManager
from agents.agent_14_grounded_answer_generation.app.reliability.timeout_manager import TimeoutManager


@dataclass
class AttemptTelemetry:
    attempt_id: str
    attempt_number: int
    provider: str
    model: str
    temperature: float
    max_output_tokens: int
    input_tokens: int
    output_tokens: int
    latency_ms: float
    status: str
    error_code: Optional[str] = None


@dataclass
class EngineInvocationResult:
    response: Optional[NormalizedProviderResponse]
    retries_count: int = 0
    fallback_used: bool = False
    attempts: List[AttemptTelemetry] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    temperature_used: float = 0.1
    top_p_used: float = 0.95
    max_output_tokens_used: int = 1024


class GenerationEngine:
    """Executes resilient multi-provider generation honoring residency, capabilities, retries & circuit breakers."""

    def __init__(
        self,
        *,
        factory: Optional[ProviderFactory] = None,
        circuit_breaker: Optional[ProviderCircuitBreaker] = None,
    ) -> None:
        self.factory = factory or ProviderFactory()
        self.circuit_breaker = circuit_breaker or ProviderCircuitBreaker()

    async def invoke(
        self,
        *,
        request: Agent14GenerateRequest,
        messages: List[ProviderMessage],
        strategy_profile: str,
    ) -> EngineInvocationResult:
        cfg = request.generation_config
        task_prof = TASK_PROFILES.get(strategy_profile, TASK_PROFILES["factual_qa"])
        temp = cfg.temperature if cfg.temperature is not None else task_prof.temperature
        top_p = cfg.top_p if cfg.top_p is not None else task_prof.top_p
        max_out = cfg.max_output_tokens if cfg.max_output_tokens is not None else task_prof.max_output_tokens
        timeout_sec = cfg.timeout_seconds if cfg.timeout_seconds is not None else settings.GENERATION_TIMEOUT_SECONDS
        max_retries = cfg.max_retries if cfg.max_retries is not None else settings.MAX_RETRIES_PER_PROVIDER

        chain = FallbackManager.resolve_provider_chain(
            factory=self.factory,
            request=request,
            requested_provider=cfg.provider,
            requested_model=cfg.model,
            min_context_window=max(1024, max_out + 512),
        )
        if not chain:
            return EngineInvocationResult(
                response=None,
                errors=["No approved provider satisfies tenant residency, privacy, and capability constraints."],
                temperature_used=temp,
                top_p_used=top_p,
                max_output_tokens_used=max_out,
            )

        attempts: List[AttemptTelemetry] = []
        errors: List[str] = []
        retries_count = 0
        primary_prov = chain[0][0]
        last_failed_prov: Optional[str] = None

        for hop_idx, (pname, model_name) in enumerate(chain):
            prov = self.factory.get_provider(pname)
            caps = prov.get_model_capabilities(model_name)

            # Budget check against target provider window before dispatching call
            eff_window = min(request.context_window_limit or caps.context_window, caps.context_window)
            budget_res = GenerationTokenBudgetManager.verify(
                messages=messages,
                context_window=eff_window,
                max_output_tokens=min(max_out, caps.max_output_tokens),
            )
            if not budget_res.fits:
                errors.append(
                    f"{pname}/{model_name}: prompt ({budget_res.prompt_tokens}) + reserve ({budget_res.reserved_output_tokens}) "
                    f"exceeds context window ({eff_window})."
                )
                continue

            try:
                self.circuit_breaker.check_allowed(pname)
            except Agent14Error as cb_exc:
                errors.append(cb_exc.message)
                continue

            if hop_idx > 0 and last_failed_prov:
                metrics_recorder.record_fallback_hop(last_failed_prov, pname)

            async def _single_call() -> NormalizedProviderResponse:
                eff_max_out = min(max_out, caps.max_output_tokens)
                eff_top_p = top_p if caps.supports_top_p else None
                if cfg.structured_output:
                    coro = prov.generate_structured(
                        messages=messages,
                        model=model_name,
                        json_schema=JSON_OUTPUT_SCHEMA,
                        request_id=request.request_id,
                        temperature=temp,
                        top_p=eff_top_p,
                        max_output_tokens=eff_max_out,
                        timeout_seconds=timeout_sec,
                    )
                else:
                    coro = prov.generate(
                        messages=messages,
                        model=model_name,
                        request_id=request.request_id,
                        temperature=temp,
                        top_p=eff_top_p,
                        max_output_tokens=eff_max_out,
                        stop_sequences=cfg.stop_sequences if caps.supports_stop_sequences else None,
                        timeout_seconds=timeout_sec,
                    )
                return await TimeoutManager.run_with_timeout(
                    coro,
                    timeout_seconds=timeout_sec,
                    label=f"{pname}/{model_name}",
                )

            t_att = time.perf_counter()

            def _on_retry(_att_no: int, _exc: Exception) -> None:
                nonlocal retries_count
                retries_count += 1

            try:
                resp = await RetryManager.execute(
                    _single_call,
                    max_retries=max_retries,
                    on_retry=_on_retry,
                )
                self.circuit_breaker.record_success(pname)
                attempts.append(
                    AttemptTelemetry(
                        attempt_id=f"ATT-{uuid.uuid4().hex[:10].upper()}",
                        attempt_number=len(attempts) + 1,
                        provider=pname,
                        model=model_name,
                        temperature=temp,
                        max_output_tokens=min(max_out, caps.max_output_tokens),
                        input_tokens=resp.token_usage.input_tokens,
                        output_tokens=resp.token_usage.output_tokens,
                        latency_ms=resp.latency_ms,
                        status="SUCCESS",
                    )
                )
                return EngineInvocationResult(
                    response=resp,
                    retries_count=retries_count,
                    fallback_used=(pname != primary_prov or hop_idx > 0),
                    attempts=attempts,
                    errors=errors,
                    temperature_used=temp,
                    top_p_used=top_p,
                    max_output_tokens_used=min(max_out, caps.max_output_tokens),
                )
            except Agent14Error as exc:
                self.circuit_breaker.record_failure(pname)
                last_failed_prov = pname
                errors.append(f"{pname}: {exc.message}")
                attempts.append(
                    AttemptTelemetry(
                        attempt_id=f"ATT-{uuid.uuid4().hex[:10].upper()}",
                        attempt_number=len(attempts) + 1,
                        provider=pname,
                        model=model_name,
                        temperature=temp,
                        max_output_tokens=min(max_out, caps.max_output_tokens),
                        input_tokens=0,
                        output_tokens=0,
                        latency_ms=round((time.perf_counter() - t_att) * 1000.0, 2),
                        status="FAILED",
                        error_code=exc.error_code,
                    )
                )
            except Exception as exc:
                self.circuit_breaker.record_failure(pname)
                last_failed_prov = pname
                errors.append(f"{pname}: unexpected error {exc}")
                attempts.append(
                    AttemptTelemetry(
                        attempt_id=f"ATT-{uuid.uuid4().hex[:10].upper()}",
                        attempt_number=len(attempts) + 1,
                        provider=pname,
                        model=model_name,
                        temperature=temp,
                        max_output_tokens=min(max_out, caps.max_output_tokens),
                        input_tokens=0,
                        output_tokens=0,
                        latency_ms=round((time.perf_counter() - t_att) * 1000.0, 2),
                        status="FAILED",
                        error_code="UNEXPECTED_PROVIDER_ERROR",
                    )
                )

        return EngineInvocationResult(
            response=None,
            retries_count=retries_count,
            fallback_used=len(attempts) > 1,
            attempts=attempts,
            errors=errors,
            temperature_used=temp,
            top_p_used=top_p,
            max_output_tokens_used=max_out,
        )
