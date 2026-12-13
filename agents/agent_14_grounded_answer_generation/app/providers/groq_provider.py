"""Async Groq Cloud Adapter Extending OpenAI-Compatible Interface."""
from typing import Optional

from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.providers.base import ModelCapabilities
from agents.agent_14_grounded_answer_generation.app.providers.openai_provider import OpenAIProvider


class GroqProvider(OpenAIProvider):
    """Async Groq OpenAI-compatible provider adapter reading GROQ_API_KEY exclusively from env."""

    def __init__(self, *, api_key: Optional[str] = None, base_url: Optional[str] = None) -> None:
        resolved_key = api_key if api_key is not None else settings.GROQ_API_KEY
        if base_url:
            resolved_url = base_url
        elif (resolved_key or "").strip().startswith("gsk_"):
            resolved_url = "https://api.groq.com/openai/v1"
        else:
            resolved_url = settings.GROK_BASE_URL or "https://api.groq.com/openai/v1"
        super().__init__(
            api_key=resolved_key,
            base_url=resolved_url,
            provider_alias="groq",
            data_residency="us",
        )

    def get_model_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(
            provider=self.provider_name,
            model=model,
            context_window=32768,
            max_output_tokens=4096,
            supports_structured_json=True,
            supports_streaming=True,
            supports_top_p=True,
            supports_stop_sequences=True,
            local_only=False,
            data_residency="us",
        )
