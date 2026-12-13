"""Async Google Gemini REST Provider Adapter (HTTPX, Env-Var Authenticated)."""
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


class GeminiProvider(BaseLLMProvider):
    """Native async Google Gemini REST provider reusing role isolation & native JSON schema output."""

    provider_name = "gemini"
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, *, api_key: Optional[str] = None) -> None:
        self._api_key = api_key if api_key is not None else settings.GEMINI_API_KEY

    def _validate_credentials(self) -> None:
        if not self._api_key or len(self._api_key.strip()) < 8:
            raise Agent14ProviderAuthError("Missing GEMINI_API_KEY / GOOGLE_API_KEY environment credential.")

    def get_model_capabilities(self, model: str) -> ModelCapabilities:
        low = (model or "").lower()
        return ModelCapabilities(
            provider=self.provider_name,
            model=model,
            context_window=65536 if "pro" in low else 32768,
            max_output_tokens=4096,
            supports_structured_json=True,
            supports_streaming=True,
            supports_top_p=True,
            supports_stop_sequences=True,
            local_only=False,
            data_residency="global",
        )

    @staticmethod
    def _build_payload(
        *,
        messages: List[ProviderMessage],
        temperature: float,
        top_p: Optional[float],
        max_output_tokens: int,
        stop_sequences: Optional[List[str]],
        json_mode: bool,
    ) -> Dict[str, Any]:
        sys_parts: List[str] = []
        contents: List[Dict[str, Any]] = []
        for m in messages:
            if m.role in ("system", "developer"):
                sys_parts.append(m.content)
            else:
                g_role = "model" if m.role == "assistant" else "user"
                contents.append({"role": g_role, "parts": [{"text": m.content}]})

        gen_cfg: Dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if top_p is not None:
            gen_cfg["topP"] = top_p
        if stop_sequences:
            gen_cfg["stopSequences"] = stop_sequences[:5]
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload: Dict[str, Any] = {
            "contents": contents or [{"role": "user", "parts": [{"text": ""}]}],
            "generationConfig": gen_cfg,
        }
        if sys_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
        return payload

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
        return await self._call_gemini(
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
        return await self._call_gemini(
            messages=messages,
            model=model,
            request_id=request_id,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            stop_sequences=None,
            json_mode=True,
            timeout_seconds=timeout_seconds,
        )

    async def _call_gemini(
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
        url = f"{self.BASE_URL}/{model}:generateContent"
        payload = self._build_payload(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            stop_sequences=stop_sequences,
            json_mode=json_mode,
        )
        t0 = time.perf_counter()
        timeout = httpx.Timeout(timeout_seconds, connect=settings.CONNECT_TIMEOUT_SECONDS)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url, params={"key": self._api_key}, json=payload)
        except httpx.TimeoutException as exc:
            raise Agent14TimeoutError("Gemini request timed out.") from exc
        except httpx.HTTPError as exc:
            raise Agent14ProviderError(f"Gemini transport error: {exc}", transient=True) from exc

        if resp.status_code in (401, 403):
            raise Agent14ProviderAuthError("Gemini API key unauthorized or invalid.")
        if resp.status_code == 429:
            raise Agent14RateLimitError("Gemini rate limit / quota exceeded.")
        if resp.status_code != 200:
            raise Agent14ProviderError(f"Gemini HTTP {resp.status_code}", transient=resp.status_code >= 500)

        try:
            data = resp.json()
            cand = (data.get("candidates") or [{}])[0]
            parts = ((cand.get("content") or {}).get("parts") or [])
            content = "".join(str(p.get("text") or "") for p in parts).strip()
            finish_reason = str(cand.get("finishReason") or "STOP").lower()
            usage = data.get("usageMetadata") or {}
        except Exception as exc:
            raise Agent14ProviderError("Malformed Gemini JSON response.", transient=True) from exc

        if not content:
            raise Agent14ProviderError("Gemini returned empty response.", transient=True)

        parsed_json = None
        if json_mode:
            try:
                parsed_json = json.loads(content)
            except Exception:
                parsed_json = None

        in_t = int(usage.get("promptTokenCount") or 0)
        out_t = int(usage.get("candidatesTokenCount") or 0)
        tot_t = int(usage.get("totalTokenCount") or (in_t + out_t))
        return NormalizedProviderResponse(
            provider=self.provider_name,
            model=model,
            generated_content=content,
            parsed_json=parsed_json,
            finish_reason="length" if "max_tokens" in finish_reason else "stop",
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
        url = f"{self.BASE_URL}/{model}:streamGenerateContent"
        payload = self._build_payload(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            stop_sequences=None,
            json_mode=False,
        )
        timeout = httpx.Timeout(timeout_seconds, connect=settings.CONNECT_TIMEOUT_SECONDS)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", url, params={"key": self._api_key, "alt": "sse"}, json=payload) as resp:
                    if resp.status_code in (401, 403):
                        raise Agent14ProviderAuthError("Gemini stream authentication failed.")
                    if resp.status_code == 429:
                        raise Agent14RateLimitError("Gemini stream rate limited.")
                    if resp.status_code != 200:
                        raise Agent14ProviderError(f"Gemini stream error {resp.status_code}", transient=resp.status_code >= 500)
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        try:
                            obj = json.loads(line[5:].strip())
                            cands = obj.get("candidates") or []
                            if cands:
                                parts = (cands[0].get("content") or {}).get("parts") or []
                                txt = "".join(str(p.get("text") or "") for p in parts)
                                if txt:
                                    yield txt
                        except Exception:
                            continue
        except httpx.TimeoutException as exc:
            raise Agent14TimeoutError("Gemini stream timed out.") from exc
        except httpx.HTTPError as exc:
            raise Agent14ProviderError(f"Gemini stream error: {exc}", transient=True) from exc

    async def health_check(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "configured": bool(self._api_key and len(self._api_key.strip()) >= 8),
            "data_residency": "global",
        }
