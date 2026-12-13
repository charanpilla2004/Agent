"""Async Anthropic Messages REST Provider Adapter (HTTPX, Env-Var Authenticated)."""
import json
import time
from typing import Any, AsyncIterator, Dict, List, Optional
import httpx

from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.exceptions import (
    Agent14ProviderAuthError,
    Agent14ProviderError,
    Agent14RateLimitError,
    Agent14TimeoutError,
)
from agents.agent_14_grounded_answer_generation.app.providers.base import (
    BaseLLMProvider,
    ModelCapabilities,
    NormalizedProviderResponse,
    NormalizedTokenUsage,
    ProviderMessage,
)


class AnthropicProvider(BaseLLMProvider):
    """Async Anthropic Claude Messages API adapter with role isolation."""

    provider_name = "anthropic"
    ENDPOINT = "https://api.anthropic.com/v1/messages"

    def __init__(self, *, api_key: Optional[str] = None) -> None:
        self._api_key = api_key if api_key is not None else settings.ANTHROPIC_API_KEY

    def _validate_credentials(self) -> None:
        if not self._api_key or len(self._api_key.strip()) < 8:
            raise Agent14ProviderAuthError("Missing ANTHROPIC_API_KEY environment credential.")

    def get_model_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(
            provider=self.provider_name,
            model=model,
            context_window=200000,
            max_output_tokens=4096,
            supports_structured_json=False,  # Structured via prompt/JSON extraction cleanly
            supports_streaming=True,
            supports_top_p=True,
            supports_stop_sequences=True,
            local_only=False,
            data_residency="us",
        )

    @staticmethod
    def _split_system(messages: List[ProviderMessage]) -> tuple[str, List[Dict[str, str]]]:
        sys_msgs = [m.content for m in messages if m.role in ("system", "developer")]
        conv = [
            {"role": "assistant" if m.role == "assistant" else "user", "content": m.content}
            for m in messages
            if m.role not in ("system", "developer")
        ]
        return "\n\n".join(sys_msgs), conv or [{"role": "user", "content": ""}]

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
        self._validate_credentials()
        sys_txt, conv = self._split_system(messages)
        payload: Dict[str, Any] = {
            "model": model,
            "system": sys_txt,
            "messages": conv,
            "temperature": temperature,
            "max_tokens": max_output_tokens,
        }
        if top_p is not None:
            payload["top_p"] = top_p
        if stop_sequences:
            payload["stop_sequences"] = stop_sequences[:4]

        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "x-request-id": request_id,
        }
        t0 = time.perf_counter()
        timeout = httpx.Timeout(timeout_seconds, connect=settings.CONNECT_TIMEOUT_SECONDS)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(self.ENDPOINT, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise Agent14TimeoutError("Anthropic request timed out.") from exc
        except httpx.HTTPError as exc:
            raise Agent14ProviderError(f"Anthropic transport error: {exc}", transient=True) from exc

        if resp.status_code in (401, 403):
            raise Agent14ProviderAuthError("Anthropic API key invalid.")
        if resp.status_code == 429:
            raise Agent14RateLimitError("Anthropic rate limit exceeded.")
        if resp.status_code != 200:
            raise Agent14ProviderError(f"Anthropic HTTP {resp.status_code}", transient=resp.status_code >= 500)

        data = resp.json()
        blocks = data.get("content") or []
        content = "".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text").strip()
        if not content:
            raise Agent14ProviderError("Anthropic returned empty content.", transient=True)
        usage = data.get("usage") or {}
        in_t = int(usage.get("input_tokens") or 0)
        out_t = int(usage.get("output_tokens") or 0)
        return NormalizedProviderResponse(
            provider=self.provider_name,
            model=model,
            generated_content=content,
            finish_reason="length" if data.get("stop_reason") == "max_tokens" else "stop",
            token_usage=NormalizedTokenUsage(input_tokens=in_t, output_tokens=out_t, total_tokens=in_t + out_t),
            request_id=request_id,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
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
        return await self.generate(
            messages=messages,
            model=model,
            request_id=request_id,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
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
        self._validate_credentials()
        sys_txt, conv = self._split_system(messages)
        payload = {
            "model": model,
            "system": sys_txt,
            "messages": conv,
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "stream": True,
        }
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        timeout = httpx.Timeout(timeout_seconds, connect=settings.CONNECT_TIMEOUT_SECONDS)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", self.ENDPOINT, json=payload, headers=headers) as resp:
                    if resp.status_code != 200:
                        raise Agent14ProviderError(f"Anthropic stream HTTP {resp.status_code}", transient=resp.status_code >= 500)
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        try:
                            obj = json.loads(line[5:].strip())
                            if obj.get("type") == "content_block_delta":
                                txt = (obj.get("delta") or {}).get("text")
                                if txt:
                                    yield str(txt)
                        except Exception:
                            continue
        except httpx.TimeoutException as exc:
            raise Agent14TimeoutError("Anthropic stream timed out.") from exc
        except httpx.HTTPError as exc:
            raise Agent14ProviderError(f"Anthropic stream error: {exc}", transient=True) from exc

    async def health_check(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "configured": bool(self._api_key and len(self._api_key.strip()) >= 8),
            "data_residency": "us",
        }
