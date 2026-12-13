"""Stage 12: Validated Query Dispatcher to Agent 06 (Query Intent Classification & Routing).
Supports internal Python service call, internal async REST dispatch with bounded retries,
and preserves Agent 4 isolation (Agent 5 never calls Agent 4).
"""
import anyio
from typing import Any, Awaitable, Callable, Optional
import httpx

from agents.agent_05_query_intake_validation.app.core.config import settings
from agents.agent_05_query_intake_validation.app.core.exceptions import DependencyUnavailableError
from agents.agent_05_query_intake_validation.app.core.logging import logger
from agents.agent_05_query_intake_validation.app.core.metrics import DEPENDENCY_FAILURES_TOTAL
from agents.agent_05_query_intake_validation.app.schemas.validated_query import ValidatedQuery

InternalDispatchHandler = Callable[[ValidatedQuery], Awaitable[dict[str, Any]] | dict[str, Any]]


class Agent06Dispatcher:
    """Dispatches immutable ValidatedQuery contracts to Agent 06 with trace propagation."""

    NEXT_AGENT_ID = "agent_06_query_intent_routing"

    def __init__(
        self,
        mode: Optional[str] = None,
        internal_handler: Optional[InternalDispatchHandler] = None,
        rest_url: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
    ):
        self.mode = (mode or settings.AGENT_06_DISPATCH_MODE).lower()
        self.internal_handler = internal_handler
        self.rest_url = rest_url or settings.AGENT_06_URL
        self.timeout_seconds = settings.AGENT_06_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
        self.max_retries = settings.AGENT_06_MAX_RETRIES if max_retries is None else max_retries

    async def dispatch(self, validated_query: ValidatedQuery, db_session: Any = None) -> dict[str, Any]:
        """Forwards validated query to Agent 06 using configured transport."""
        if self.mode == "internal":
            return await self._dispatch_internal(validated_query, db_session=db_session)
        if self.mode == "rest":
            return await self._dispatch_rest(validated_query)
        return {
            "dispatch_status": "QUEUED_CONTRACT_EMITTED",
            "next_agent": self.NEXT_AGENT_ID,
            "transport": "queue",
            "request_id": validated_query.request_id,
        }

    async def _dispatch_internal(self, validated_query: ValidatedQuery, db_session: Any = None) -> dict[str, Any]:
        if self.internal_handler is not None:
            try:
                result = self.internal_handler(validated_query)
                if hasattr(result, "__await__"):
                    result = await result
                return {
                    "dispatch_status": "DISPATCHED_INTERNAL",
                    "next_agent": self.NEXT_AGENT_ID,
                    "downstream": result,
                }
            except Exception as exc:
                DEPENDENCY_FAILURES_TOTAL.labels(dependency="dispatcher").inc()
                logger.error("Agent 06 internal dispatch failed: %s", exc)
                raise DependencyUnavailableError(
                    code="AGENT_06_DISPATCH_FAILED",
                    message="Failed to dispatch validated query to Agent 06.",
                ) from exc

        # Default internal dispatch into active Agent 06 interface
        try:
            from agents.agent_06_query_intent_routing.interface import Agent06Interface

            plan = Agent06Interface.plan_from_validated_query(
                validated_query,
                db_session=db_session,
            )
            return {
                "dispatch_status": "DISPATCHED_INTERNAL",
                "next_agent": self.NEXT_AGENT_ID,
                "handoff_contract": "ValidatedQuery (v1.0.0)",
                "request_id": validated_query.request_id,
                "trace_id": validated_query.trace_id,
                "downstream": plan.model_dump(mode="json"),
            }
        except Exception as exc:
            DEPENDENCY_FAILURES_TOTAL.labels(dependency="dispatcher").inc()
            logger.error("Agent 06 default internal dispatch failed: %s", exc)
            raise DependencyUnavailableError(
                code="AGENT_06_DISPATCH_FAILED",
                message="Failed to dispatch validated query to Agent 06.",
            ) from exc

    async def _dispatch_rest(self, validated_query: ValidatedQuery) -> dict[str, Any]:
        if not self.rest_url:
            DEPENDENCY_FAILURES_TOTAL.labels(dependency="dispatcher").inc()
            raise DependencyUnavailableError(
                code="AGENT_06_URL_NOT_CONFIGURED",
                message="Agent 06 REST dispatch URL is not configured.",
            )

        headers = {
            "Content-Type": "application/json",
            "X-Request-ID": validated_query.request_id,
            "X-Trace-ID": validated_query.trace_id,
            "traceparent": validated_query.traceparent,
        }
        payload = validated_query.model_dump(mode="json")

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    resp = await client.post(self.rest_url, json=payload, headers=headers)
                if resp.status_code < 400:
                    return {
                        "dispatch_status": "DISPATCHED_REST",
                        "next_agent": self.NEXT_AGENT_ID,
                        "downstream": resp.json() if resp.content else {},
                    }
                if 400 <= resp.status_code < 500:
                    # Do NOT retry deterministic 4xx rejection from downstream
                    raise DependencyUnavailableError(
                        code="AGENT_06_REJECTED_REQUEST",
                        message=f"Downstream Agent 06 returned HTTP {resp.status_code}.",
                    )
                last_exc = RuntimeError(f"Agent 06 returned HTTP {resp.status_code}")
            except DependencyUnavailableError:
                raise
            except (httpx.TimeoutException, httpx.TransportError, RuntimeError) as exc:
                last_exc = exc

            if attempt < self.max_retries:
                await anyio.sleep(0.05 * (2 ** attempt))

        DEPENDENCY_FAILURES_TOTAL.labels(dependency="dispatcher").inc()
        logger.error("Agent 06 REST dispatch exhausted retries: %s", last_exc)
        raise DependencyUnavailableError(
            code="AGENT_06_UNAVAILABLE",
            message="Downstream query routing agent is temporarily unavailable.",
        )
