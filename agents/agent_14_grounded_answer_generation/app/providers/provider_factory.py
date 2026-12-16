"""Provider Factory & Model Registry for Agent 14."""
from typing import Dict, List, Optional

from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.exceptions import Agent14ValidationError
from agents.agent_14_grounded_answer_generation.app.providers.anthropic_provider import AnthropicProvider
from agents.agent_14_grounded_answer_generation.app.providers.base import BaseLLMProvider
from agents.agent_14_grounded_answer_generation.app.providers.gemini_provider import GeminiProvider
from agents.agent_14_grounded_answer_generation.app.providers.groq_provider import GroqProvider
from agents.agent_14_grounded_answer_generation.app.providers.ollama_provider import OllamaProvider
from agents.agent_14_grounded_answer_generation.app.providers.openai_provider import OpenAIProvider

DEFAULT_MODELS_BY_PROVIDER: Dict[str, str] = {
    "gemini": settings.DEFAULT_MODEL or "gemini-3.1-flash-lite-preview",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
    "groq": settings.GROK_MODEL or "openai/gpt-oss-120b",
    "grok": settings.GROK_MODEL or "grok-2-latest",
    "ollama": "llama3.1:8b",
}


class ProviderFactory:
    """Thread-safe registry & factory allowing runtime custom/OpenAI-compatible providers."""

    def __init__(self) -> None:
        self._custom_instances: Dict[str, BaseLLMProvider] = {}
        groq_inst = GroqProvider()
        self._default_instances: Dict[str, BaseLLMProvider] = {
            "gemini": GeminiProvider(),
            "openai": OpenAIProvider(),
            "anthropic": AnthropicProvider(),
            "groq": groq_inst,
            "grok": groq_inst,
            "ollama": OllamaProvider(),
        }

    def register_provider(self, name: str, provider: BaseLLMProvider) -> None:
        self._custom_instances[name.strip().lower()] = provider

    def get_provider(self, name: str) -> BaseLLMProvider:
        key = (name or "gemini").strip().lower()
        if key in self._custom_instances:
            return self._custom_instances[key]
        if key in self._default_instances:
            return self._default_instances[key]
        raise Agent14ValidationError(
            f"Unsupported LLM provider '{name}'.",
            details={"supported": list(self.available_provider_names())},
        )

    def resolve_model(self, provider_name: str, requested_model: Optional[str]) -> str:
        if requested_model and requested_model.strip():
            return requested_model.strip()
        return DEFAULT_MODELS_BY_PROVIDER.get(provider_name.strip().lower(), "gemini-1.5-flash")

    def available_provider_names(self) -> List[str]:
        return list(dict.fromkeys(list(self._default_instances.keys()) + list(self._custom_instances.keys())))
