"""Bounded structured-JSON LLM helper reusing shared GeminiClient (fail-safe deterministic fallback)."""
import json
import re
from typing import Any, Dict, Optional

from agents.agent_06_query_intent_routing.app.config.settings import settings
from shared.gemini_client import get_gemini_client


def _extract_json_block(raw_text: str) -> Optional[Any]:
    """Parses JSON object or array from an LLM response safely."""
    if not raw_text:
        return None
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    # Fallback: locate outermost {...} or [...]
    obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
    if obj_match:
        try:
            return json.loads(obj_match.group(1))
        except Exception:
            return None
    return None


class StructuredLLMClient:
    """Thin bounded wrapper around shared.gemini_client for Agent 06 planning signals."""

    def __init__(self, llm_client: Optional[Any] = None, enabled: bool = True):
        self._client = llm_client
        self.enabled = enabled

    @property
    def is_available(self) -> bool:
        if not self.enabled:
            return False
        client = self._get_client()
        return bool(client and getattr(client, "is_configured", False))

    def _get_client(self) -> Optional[Any]:
        if self._client is not None:
            return self._client
        try:
            client = get_gemini_client()
            if getattr(client, "timeout", None) != settings.LLM_TIMEOUT_SECONDS:
                client.timeout = settings.LLM_TIMEOUT_SECONDS
            return client
        except Exception:
            return None

    def generate_json(
        self,
        *,
        prompt: str,
        system_instruction: str,
        temperature: float = 0.0,
        max_output_tokens: int = 700,
    ) -> Optional[Dict[str, Any]]:
        """Executes LLM call expecting a JSON dictionary; returns None on error/invalid output."""
        if not self.is_available:
            return None
        client = self._get_client()
        if client is None:
            return None
        try:
            raw = client.generate_content(
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        except Exception:
            return None

        parsed = _extract_json_block(raw or "")
        return parsed if isinstance(parsed, dict) else None
