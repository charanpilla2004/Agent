"""Central Multi-Provider LLM Client for Multi-Agent RAG.

Provides a unified interface to Google Gemini models (Gemini 1.5 Flash / Pro)
with automatic, high-availability fallback to Grok / Groq (xAI & GroqCloud)
whenever Gemini fails, exceeds quota, or is unavailable.
"""

import os
import json
import logging
import time
from pathlib import Path
from typing import Any, Optional
from backend.monitoring.tracing import trace_agent

try:
    from dotenv import load_dotenv
    # Load .env from project root
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
except ImportError:
    pass

logger = logging.getLogger("llm_client")

GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
XAI_API_URL = "https://api.x.ai/v1/chat/completions"

# Process-wide cooldown map so quota-exhausted / 429 models are skipped immediately across agents
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}


def _is_model_cooled_down(key: str) -> bool:
    return time.monotonic() < _MODEL_COOLDOWN_UNTIL.get(key, 0.0)


def _mark_model_cooldown(key: str, status_code: int, body: str) -> None:
    low = (body or "").lower()
    if status_code == 404 or "per day" in low or "rpd" in low or "exceeded your current quota" in low:
        ttl = 900.0  # 15 minutes for daily quota exhaustion or missing model
    elif status_code in (429, 503):
        ttl = 60.0   # 60s for per-minute burst or temporary demand spike
    else:
        return
    _MODEL_COOLDOWN_UNTIL[key] = time.monotonic() + ttl


class GeminiClient:
    """Production client with Google Gemini as primary and Grok/Groq as automatic fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: str = "gemini-3.1-flash-lite-preview",
        timeout_seconds: float = 30.0,
    ):
        # Primary: Google Gemini
        self.api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or ""
        )
        self.default_model = os.getenv("GEMINI_MODEL") or default_model
        self.timeout = timeout_seconds

        # Fallback: Grok / Groq
        self.fallback_api_key = (
            os.getenv("GROK_API_KEY")
            or os.getenv("GROQ_API_KEY")
            or os.getenv("XAI_API_KEY")
            or ""
        )
        self.fallback_model = os.getenv("FALLBACK_LLM_MODEL") or os.getenv("GROK_MODEL") or "openai/gpt-oss-120b"
        self.last_provider_used: Optional[str] = None

    @property
    def is_gemini_configured(self) -> bool:
        """Returns True if a non-empty Gemini API key is present."""
        return bool(self.api_key and len(self.api_key.strip()) > 10)

    @property
    def is_fallback_configured(self) -> bool:
        """Returns True if a Grok/Groq fallback key is present."""
        return bool(self.fallback_api_key and len(self.fallback_api_key.strip()) > 10)

    @property
    def is_configured(self) -> bool:
        """Returns True if either primary or fallback LLM provider is available."""
        return self.is_gemini_configured or self.is_fallback_configured

    def _call_gemini(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> Optional[str]:
        """Direct call to Google Gemini REST endpoint with model fallback and cooldowns."""
        import requests

        candidates = list(
            dict.fromkeys(
                [
                    model or self.default_model,
                    "gemini-3.1-flash-lite-preview",
                    "gemini-3-flash-preview",
                    "gemma-4-26b-a4b-it",
                ]
            )
        )
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        last_err: Optional[str] = None
        for target_model in candidates:
            cd_key = f"gemini:{target_model}"
            if _is_model_cooled_down(cd_key):
                continue
            url = f"{GEMINI_API_URL.format(model=target_model)}?key={self.api_key}"
            response = requests.post(url, json=payload, timeout=self.timeout)
            if response.status_code != 200:
                _mark_model_cooldown(cd_key, response.status_code, response.text)
                last_err = f"Gemini HTTP {response.status_code} ({target_model}): {response.text[:200]}"
                continue

            data = response.json()
            cands = data.get("candidates", [])
            if cands:
                parts = cands[0].get("content", {}).get("parts", [])
                if parts:
                    text = parts[0].get("text", "").strip()
                    if text:
                        return text
            last_err = f"Gemini returned empty candidate content ({target_model})"

        raise RuntimeError(last_err or "All Gemini models currently in rate-limit cooldown")

    def _call_fallback(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> Optional[str]:
        """Calls Grok (xAI) or Groq (GroqCloud) as high-speed resilient fallback."""
        import requests

        key = self.fallback_api_key.strip()
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }

        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        # Deduplicated fallback chain avoiding repeated calls to exhausted models
        if key.startswith("gsk_"):
            endpoint = GROQ_API_URL
            candidate_models = list(
                dict.fromkeys(
                    [
                        self.fallback_model,
                        "openai/gpt-oss-120b",
                        "openai/gpt-oss-20b",
                        "qwen/qwen3.8-27b",
                    ]
                )
            )
        else:
            endpoint = XAI_API_URL
            candidate_models = ["grok-2-latest", "grok-beta", "grok-2"]

        for model in candidate_models:
            cd_key = f"groq:{model}"
            if _is_model_cooled_down(cd_key):
                continue
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_output_tokens,
            }
            try:
                response = requests.post(endpoint, headers=headers, json=payload, timeout=self.timeout)
                if response.status_code == 200:
                    data = response.json()
                    choices = data.get("choices", [])
                    if choices:
                        content = choices[0].get("message", {}).get("content", "").strip()
                        if content:
                            logger.info("Successfully generated response using fallback provider (model: %s)", model)
                            return content
                else:
                    _mark_model_cooldown(cd_key, response.status_code, response.text)
                    logger.warning("Fallback model %s returned status %s: %s", model, response.status_code, response.text[:200])
            except Exception as e:
                logger.warning("Fallback model %s failed: %s", model, e)

        return None

    @trace_agent(name="LLM_Inference_MultiProvider", run_type="llm", tags=["llm", "gemini-grok"])
    def generate_content(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> Optional[str]:
        """Generates text content using Gemini, falling back to Grok/Groq if Gemini fails."""
        if not self.is_configured:
            logger.warning("GeminiClient: Neither Gemini nor Grok/Groq API keys configured.")
            return None

        # 1. Attempt Primary: Google Gemini
        if self.is_gemini_configured:
            try:
                result = self._call_gemini(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    model=model,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
                if result:
                    self.last_provider_used = "gemini"
                    return result
            except Exception as exc:
                logger.warning("Primary provider (Google Gemini) failed: %s. Initiating fallback to Grok...", exc)

        # 2. Attempt Fallback: Grok / Groq
        if self.is_fallback_configured:
            logger.info("Executing fallback call via Grok / Groq...")
            try:
                result = self._call_fallback(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
                if result:
                    self.last_provider_used = "grok_fallback"
                    return result
            except Exception as exc:
                logger.error("Fallback provider (Grok) failed: %s", exc)

        return None

    def synthesize_answer(
        self,
        query: str,
        context_passages: list[dict[str, Any]],
        document_titles: list[str],
    ) -> Optional[str]:
        """Synthesizes a grounded answer using retrieved document chunks."""
        if not self.is_configured:
            return None

        formatted_context = []
        for idx, p in enumerate(context_passages[:6], start=1):
            source = f"[{p.get('file_name', 'Doc')}, Page {p.get('page_number', 1)}]"
            formatted_context.append(f"Passage [{idx}] {source}:\n{p.get('text', '')}\n")

        context_str = "\n".join(formatted_context)
        system_instruction = (
            "You are a factual, enterprise AI assistant in a Multi-Agent RAG system. "
            "Answer the user's question STRICTLY based on the provided retrieved passages. "
            "Always cite sources in brackets like [Doc, Page X]. "
            "If the answer cannot be found in the passages, state that fact clearly. Do not hallucinate."
        )

        prompt = (
            f"User Question: {query}\n\n"
            f"Available Evidence Passages:\n{context_str}\n\n"
            f"Please provide a well-structured, grounded answer with clear citations:"
        )

        return self.generate_content(prompt=prompt, system_instruction=system_instruction, temperature=0.1)

    def extract_semantic_summary(self, text: str, max_sentences: int = 3) -> Optional[str]:
        """Generates an executive abstractive summary with primary -> fallback redundancy."""
        if not self.is_configured or not text:
            return None

        prompt = (
            f"Provide an accurate, executive summary of the following document in exactly {max_sentences} sentences. "
            f"Highlight key entities, numbers, and the primary objective.\n\n"
            f"Document Content:\n{text[:6000]}"
        )
        return self.generate_content(prompt=prompt, temperature=0.1, max_output_tokens=300)


# Singleton factory
_default_client: Optional[GeminiClient] = None


def get_gemini_client() -> GeminiClient:
    """Returns singleton GeminiClient initialized from environment with Grok fallback."""
    global _default_client
    if _default_client is None:
        _default_client = GeminiClient()
    return _default_client


def get_llm_client() -> GeminiClient:
    """Alias for get_gemini_client representing multi-provider resilient LLM client."""
    return get_gemini_client()
