"""Async Local Ollama Provider Adapter (Local-Only Data Residency)."""
import json
import time
from typing import Any, AsyncIterator, Dict, List, Optional
import httpx

from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.exceptions import (
    Agent14ProviderError,
    Agent14TimeoutError,
)
from agents.agent_14_grounded_answer_generation.app.providers.base import (
    BaseLLMProvider,
    ModelCapabilities,
    NormalizedProviderResponse,
    NormalizedTokenUsage,
    ProviderMessage,
)


class OllamaProvider(BaseLLMProvider):
    """Local Ollama provider keeping tenant evidence strictly on-host (data_residency='local')."""

    provider_name = "ollama"

    def __init__(self, *, base_url: Optional[str] = None) -> None:
        self._base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")

    def get_model_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(
            provider=self.provider_name,
            model=model,
            context_window=16384,
            max_output_tokens=2048,
            supports_structured_json=True,
            supports_streaming=True,
            supports_top_p=True,
            supports_stop_sequences=True,
            local_only=True,
            data_residency="local",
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
        return await self._call_ollama(
            messages=messages,
            model=model,
            request_id=request_id,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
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
        return await self._call_ollama(
            messages=messages,
            model=model,
            request_id=request_id,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            json_mode=True,
            timeout_seconds=timeout_seconds,
        )

    async def _call_ollama(
        self,
        *,
        messages: List[ProviderMessage],
        model: str,
        request_id: str,
        temperature: float,
        top_p: Optional[float],
        max_output_tokens: int,
        json_mode: bool,
        timeout_seconds: float,
    ) -> NormalizedProviderResponse:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system" if m.role == "developer" else m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_output_tokens},
        }
        if top_p is not None:
            payload["options"]["top_p"] = top_p
        if json_mode:
            payload["format"] = "json"

        t0 = time.perf_counter()
        timeout = httpx.Timeout(timeout_seconds, connect=settings.CONNECT_TIMEOUT_SECONDS)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self._base_url}/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise Agent14TimeoutError("Ollama request timed out.") from exc
        except httpx.HTTPError as exc:
            raise Agent14ProviderError(f"Ollama unreachable: {exc}", transient=True) from exc

        if resp.status_code != 200:
            raise Agent14ProviderError(f"Ollama HTTP {resp.status_code}", transient=resp.status_code >= 500)

        data = resp.json()
        content = str((data.get("message") or {}).get("content") or "").strip()
        if not content:
            raise Agent14ProviderError("Ollama returned empty output.", transient=True)

        parsed_json = None
        if json_mode:
            try:
                parsed_json = json.loads(content)
            except Exception:
                parsed_json = None

        in_t = int(data.get("prompt_eval_count") or 0)
        out_t = int(data.get("eval_count") or 0)
        return NormalizedProviderResponse(
            provider=self.provider_name,
            model=model,
            generated_content=content,
            parsed_json=parsed_json,
            finish_reason="stop",
            token_usage=NormalizedTokenUsage(input_tokens=in_t, output_tokens=out_t, total_tokens=in_t + out_t),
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
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system" if m.role == "developer" else m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {"temperature": temperature, "num_predict": max_output_tokens},
        }
        timeout = httpx.Timeout(timeout_seconds, connect=settings.CONNECT_TIMEOUT_SECONDS)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", f"{self._base_url}/api/chat", json=payload) as resp:
                    if resp.status_code != 200:
                        raise Agent14ProviderError(f"Ollama stream HTTP {resp.status_code}", transient=resp.status_code >= 500)
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            txt = (obj.get("message") or {}).get("content")
                            if txt:
                                yield str(txt)
                            if obj.get("done"):
                                break
                        except Exception:
                            continue
        except httpx.TimeoutException as exc:
            raise Agent14TimeoutError("Ollama stream timed out.") from exc
        except httpx.HTTPError as exc:
            raise Agent14ProviderError(f"Ollama stream error: {exc}", transient=True) from exc

    async def health_check(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "configured": bool(self._base_url),
            "base_url": self._base_url,
            "data_residency": "local",
        }
