"""Abstract Multi-Provider LLM Interface, Normalized Response & Capabilities."""
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class ModelCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    context_window: int = 32768
    max_output_tokens: int = 4096
    supports_structured_json: bool = True
    supports_streaming: bool = True
    supports_top_p: bool = True
    supports_stop_sequences: bool = True
    local_only: bool = False
    data_residency: str = "cloud"  # local | us | eu | global


class ProviderMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str  # system | developer | user | assistant
    content: str


class NormalizedTokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class NormalizedProviderResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    generated_content: str
    parsed_json: Optional[Dict[str, Any]] = None
    finish_reason: str = "stop"
    token_usage: NormalizedTokenUsage = Field(default_factory=NormalizedTokenUsage)
    request_id: str
    latency_ms: float = 0.0
    provider_error_details: Optional[str] = None


class BaseLLMProvider(ABC):
    """Unified async LLM provider abstraction with zero provider-specific leakage into core logic."""

    provider_name: str = "base"

    @abstractmethod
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
        ...

    @abstractmethod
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
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    async def health_check(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def get_model_capabilities(self, model: str) -> ModelCapabilities:
        ...
