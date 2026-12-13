"""Pytest Fixtures & Mock Async LLM Providers for Agent 14 Verification."""
import json
from typing import Any, AsyncIterator, Callable, Dict, List, Optional
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base
from agents.agent_14_grounded_answer_generation.app.providers.base import (
    BaseLLMProvider,
    ModelCapabilities,
    NormalizedProviderResponse,
    NormalizedTokenUsage,
    ProviderMessage,
)


class MockAsyncProvider(BaseLLMProvider):
    """Configurable deterministic async provider mock supporting failures, repairs, and streaming."""

    def __init__(
        self,
        *,
        name: str = "mock_primary",
        local_only: bool = False,
        residency: str = "global",
        handler: Optional[Callable[[List[ProviderMessage], int], Any]] = None,
    ) -> None:
        self.provider_name = name
        self._local_only = local_only
        self._residency = residency
        self._handler = handler
        self.call_count = 0

    def get_model_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(
            provider=self.provider_name,
            model=model,
            context_window=32768,
            max_output_tokens=2048,
            supports_structured_json=True,
            supports_streaming=True,
            local_only=self._local_only,
            data_residency=self._residency,
        )

    async def generate(
        self,
        *,
        messages: List[ProviderMessage],
        model: str,
        request_id: str,
        temperature: float = 0.1,
        top_p: Optional[float] = None,
        max_output_tokens: int = 1024,
        stop_sequences: Optional[List[str]] = None,
        timeout_seconds: float = 25.0,
    ) -> NormalizedProviderResponse:
        return await self.generate_structured(
            messages=messages,
            model=model,
            json_schema={},
            request_id=request_id,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )

    async def generate_structured(
        self,
        *,
        messages: List[ProviderMessage],
        model: str,
        json_schema: Dict[str, Any],
        request_id: str,
        temperature: float = 0.1,
        top_p: Optional[float] = None,
        max_output_tokens: int = 1024,
        timeout_seconds: float = 25.0,
    ) -> NormalizedProviderResponse:
        self.call_count += 1
        out = self._handler(messages, self.call_count) if self._handler else {
            "answer": "Default grounded answer.",
            "status": "ANSWERED",
            "claims": [],
            "limitations": [],
        }
        if isinstance(out, Exception):
            raise out
        raw = out if isinstance(out, str) else json.dumps(out)
        parsed = out if isinstance(out, dict) else None
        return NormalizedProviderResponse(
            provider=self.provider_name,
            model=model,
            generated_content=raw,
            parsed_json=parsed,
            finish_reason="stop",
            token_usage=NormalizedTokenUsage(input_tokens=120, output_tokens=45, total_tokens=165),
            request_id=request_id,
            latency_ms=12.5,
        )

    async def stream(
        self,
        *,
        messages: List[ProviderMessage],
        model: str,
        request_id: str,
        temperature: float = 0.1,
        top_p: Optional[float] = None,
        max_output_tokens: int = 1024,
        timeout_seconds: float = 25.0,
    ) -> AsyncIterator[str]:
        yield "Stream chunk 1 "
        yield "Stream chunk 2"

    async def health_check(self) -> Dict[str, Any]:
        return {"provider": self.provider_name, "configured": True, "data_residency": self._residency}


@pytest.fixture()
def isolated_db_session(tmp_path):
    db_file = tmp_path / "test_agent14.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()
