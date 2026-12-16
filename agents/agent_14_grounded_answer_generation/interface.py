"""Zero-HTTP Integration Facade Connecting Agent 13 Output cleanly into Agent 14 Generation & ChatOrchestrator."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional
from sqlalchemy.orm import Session

from agents.agent_14_grounded_answer_generation.app.context.context_loader import ContextLoader
from agents.agent_14_grounded_answer_generation.app.models.request_models import GenerationConfigInput
from agents.agent_14_grounded_answer_generation.app.models.response_models import Agent14GenerateResponse
from agents.agent_14_grounded_answer_generation.app.services.generation_service import (
    GroundedGenerationService,
)


class Agent14Interface:
    """In-process adapter translating Agent 13 Agent13ContextPackage into Agent 14 grounded generation."""

    _default_service: Optional[GroundedGenerationService] = None

    @classmethod
    def get_service(cls) -> GroundedGenerationService:
        if cls._default_service is None:
            cls._default_service = GroundedGenerationService()
        return cls._default_service

    @classmethod
    async def generate_from_context_async(
        cls,
        *,
        context_package: Any,
        validated_query: Optional[Any] = None,
        routing_plan: Optional[Any] = None,
        db_session: Optional[Session] = None,
        allow_extractive_fallback: bool = False,
        service: Optional[GroundedGenerationService] = None,
        conversation_id: Optional[str] = None,
        conversation_history: Optional[List[dict]] = None,
        conversation_memory_context: str = "",
    ) -> Agent14GenerateResponse:
        kb_ids: List[str] = []
        if routing_plan is not None and getattr(routing_plan, "execution_plan", None) is not None:
            kb_ids = list(getattr(routing_plan.execution_plan, "knowledge_base_ids", []) or [])

        tenant_id = str(getattr(validated_query, "tenant_id", None) or getattr(context_package, "tenant_id"))
        req_id = str(getattr(validated_query, "request_id", None) or getattr(context_package, "request_id"))
        user_id = getattr(validated_query, "user_id", None) or getattr(context_package, "user_id", None)

        req = ContextLoader.from_agent13_package(
            package=context_package,
            request_id=req_id,
            verified_tenant_id=tenant_id,
            verified_user_id=str(user_id) if user_id else None,
            authorized_kb_ids=kb_ids,
            generation_config=GenerationConfigInput(allow_extractive_fallback=allow_extractive_fallback),
            conversation_id=conversation_id,
            conversation_history=conversation_history,
            conversation_memory_context=conversation_memory_context,
        )
        svc = service or cls.get_service()
        return await svc.generate(
            req,
            verified_tenant_id=tenant_id,
            db_session=db_session,
        )

    @classmethod
    def generate_from_context_sync(
        cls,
        *,
        context_package: Any,
        validated_query: Optional[Any] = None,
        routing_plan: Optional[Any] = None,
        db_session: Optional[Session] = None,
        allow_extractive_fallback: bool = True,
        service: Optional[GroundedGenerationService] = None,
        conversation_id: Optional[str] = None,
        conversation_history: Optional[List[dict]] = None,
        conversation_memory_context: str = "",
    ) -> Agent14GenerateResponse:
        """Safe synchronous bridge supporting invocation from inside or outside an active asyncio loop."""
        coro = cls.generate_from_context_async(
            context_package=context_package,
            validated_query=validated_query,
            routing_plan=routing_plan,
            db_session=db_session,
            allow_extractive_fallback=allow_extractive_fallback,
            service=service,
            conversation_id=conversation_id,
            conversation_history=conversation_history,
            conversation_memory_context=conversation_memory_context,
        )
        try:
            asyncio.get_running_loop()
            from agents.agent_14_grounded_answer_generation.app.config import settings as a14_settings
            sync_timeout = max(
                90.0,
                float(a14_settings.GENERATION_TIMEOUT_SECONDS) * (int(a14_settings.MAX_REGENERATION_ATTEMPTS) + 2) + 15.0,
            )
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result(timeout=sync_timeout)
        except RuntimeError:
            return asyncio.run(coro)
