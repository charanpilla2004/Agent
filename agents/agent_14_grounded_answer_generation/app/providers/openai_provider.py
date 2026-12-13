"""Async OpenAI & OpenAI-Compatible HTTPX Provider Adapter."""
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


def _map_http_error(provider: str, status_code: int, body_text: str) -> Agent14ProviderError:
    snippet = (body_text or "")[:300]
    if status_code in (401, 403):
        return Agent14ProviderAuthError(f"{provider} authentication/permission error ({status_code}).", details={"status": status_code})
    if status_code == 429:
        return Agent14RateLimitError(f"{provider} rate limit exceeded.", details={"status": status_code})
    transient = status_code >= 500 or status_code == 408
    return Agent14ProviderError(
        f"{provider} API error ({status_code}): {snippet}",
        transient=transient,
        details={"status": status_code},
    )


class OpenAIProvider(BaseLLMProvider):
    """Async adapter supporting OpenAI and custom OpenAI-compatible endpoints via HTTPX."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_alias: str = "openai",
        data_residency: str = "global",
    ) -> None:
        self._api_key = api_key if api_key is not None else settings.OPENAI_API_KEY
        self._base_url = (base_url or settings.OPENAI_BASE_URL).rstrip("/")
        self.provider_name = provider_alias
        self._residency = data_residency

    def _validate_credentials(self) -> None:
        if not self._api_key or len(self._api_key.strip()) < 8:
            raise Agent14ProviderAuthError(f"Missing or invalid API key configured for provider '{self.provider_name}'.")

    def get_model_capabilities(self, model: str) -> ModelCapabilities:
        low = (model or "").lower()
        return ModelCapabilities(
            provider=self.provider_name,
            model=model,
            context_window=128000 if "gpt-4o" in low else 32768,
            max_output_tokens=4096,
            supports_structured_json=True,
            supports_streaming=True,
            supports_top_p=not low.startswith("o1"),
            supports_stop_sequences=not low.startswith("o1"),
            local_only=False,
            data_residency=self._residency,
        )

    @staticmethod
    def _to_chat_messages(messages: List[ProviderMessage]) -> List[Dict[str, str]]:
        return [
            {"role": "system" if m.role == "developer" else m.role, "content": m.content}
            for m in messages
        ]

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
        return await self._post_chat(
            messages=messages,
            model=model,
            request_id=request_id,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            stop_sequences=stop_sequences,
            json_mode=False,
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
        caps = self.get_model_capabilities(model)
        return await self._post_chat(
            messages=messages,
            model=model,
            request_id=request_id,
            temperature=temperature,
            top_p=top_p if caps.supports_top_p else None,
            max_output_tokens=max_output_tokens,
            stop_sequences=None,
            json_mode=caps.supports_structured_json,
            timeout_seconds=timeout_seconds,
        )

    async def _post_chat(
        self,
        *,
        messages: List[ProviderMessage],
        model: str,
        request_id: str,
        temperature: float,
        top_p: Optional[float],
        max_output_tokens: int,
        stop_sequences: Optional[List[str]],
        json_mode: bool,
        timeout_seconds: float,
    ) -> NormalizedProviderResponse:
        self._validate_credentials()
        caps = self.get_model_capabilities(model)
        payload: Dict[str, Any] = {
            "model": model,
            "messages": self._to_chat_messages(messages),
            "temperature": temperature,
            "max_tokens": min(max_output_tokens, caps.max_output_tokens),
        }
        if top_p is not None and caps.supports_top_p:
            payload["top_p"] = top_p
        if stop_sequences and caps.supports_stop_sequences:
            payload["stop"] = stop_sequences[:4]
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Request-ID": request_id,
        }
        t0 = time.perf_counter()
        timeout = httpx.Timeout(timeout_seconds, connect=settings.CONNECT_TIMEOUT_SECONDS)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self._base_url}/chat/completions", json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise Agent14TimeoutError(f"{self.provider_name} request timed out.") from exc
        except httpx.HTTPError as exc:
            raise Agent14ProviderError(f"{self.provider_name} transport error: {exc}", transient=True) from exc

        if resp.status_code != 200:
            raise _map_http_error(self.provider_name, resp.status_code, resp.text)

        try:
            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            content = str((choice.get("message") or {}).get("content") or "").strip()
            finish_reason = str(choice.get("finish_reason") or "stop")
            usage_raw = data.get("usage") or {}
        except Exception as exc:
            raise Agent14ProviderError(f"{self.provider_name} returned malformed JSON response.", transient=True) from exc

        if not content:
            raise Agent14ProviderError(f"{self.provider_name} returned empty content.", transient=True)

        parsed_json = None
        if json_mode:
            try:
                parsed_json = json.loads(content)
            except Exception:
                parsed_json = None

        in_t = int(usage_raw.get("prompt_tokens") or 0)
        out_t = int(usage_raw.get("completion_tokens") or 0)
        tot_t = int(usage_raw.get("total_tokens") or (in_t + out_t))
        return NormalizedProviderResponse(
            provider=self.provider_name,
            model=model,
            generated_content=content,
            parsed_json=parsed_json,
            finish_reason=finish_reason,
            token_usage=NormalizedTokenUsage(input_tokens=in_t, output_tokens=out_t, total_tokens=tot_t),
            request_id=request_id,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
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
        payload: Dict[str, Any] = {
            "model": model,
            "messages": self._to_chat_messages(messages),
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Request-ID": request_id,
        }
        timeout = httpx.Timeout(timeout_seconds, connect=settings.CONNECT_TIMEOUT_SECONDS)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", f"{self._base_url}/chat/completions", json=payload, headers=headers) as resp:
                    if resp.status_code != 200:
                        body = await resp.aread()
                        raise _map_http_error(self.provider_name, resp.status_code, body.decode("utf-8", errors="ignore"))
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        chunk = line[5:].strip()
                        if chunk == "[DONE]":
                            break
                        try:
                            obj = json.loads(chunk)
                            delta = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content")
                            if delta:
                                yield str(delta)
                        except Exception:
                            continue
        except httpx.TimeoutException as exc:
            raise Agent14TimeoutError(f"{self.provider_name} stream timed out.") from exc
        except httpx.HTTPError as exc:
            raise Agent14ProviderError(f"{self.provider_name} stream failed: {exc}", transient=True) from exc

    async def health_check(self) -> Dict[str, Any]:
        configured = bool(self._api_key and len(self._api_key.strip()) >= 8)
        return {
            "provider": self.provider_name,
            "configured": configured,
            "base_url": self._base_url,
            "data_residency": self._residency,
        }
