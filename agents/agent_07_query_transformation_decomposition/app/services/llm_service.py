"""Agent 7 LLM Service reusing central shared.gemini_client with prompt loading & token tracking."""
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, Optional

from agents.agent_07_query_transformation_decomposition.app.core.config import settings
from agents.agent_07_query_transformation_decomposition.app.monitoring.metrics import (
    AGENT7_LLM_LATENCY_SECONDS,
    AGENT7_TOKENS_TOTAL,
)
from shared.gemini_client import get_gemini_client


PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


def _parse_json_response(raw_text: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                obj = json.loads(match.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


class Agent7LLMService:
    """Thin resilient adapter around shared.gemini_client for Agent 7 prompts."""

    def __init__(self, llm_client: Optional[Any] = None, enabled: Optional[bool] = None):
        self._client = llm_client
        self.enabled = settings.USE_LLM if enabled is None else enabled
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    @property
    def model_name(self) -> str:
        c = self._get_client()
        return str(getattr(c, "default_model", settings.LLM_MODEL)) if c else "deterministic"

    @property
    def is_available(self) -> bool:
        if not self.enabled:
            return False
        c = self._get_client()
        return bool(c and getattr(c, "is_configured", False))

    def _get_client(self) -> Optional[Any]:
        if self._client is not None:
            return self._client
        try:
            c = get_gemini_client()
            if hasattr(c, "timeout"):
                c.timeout = settings.LLM_TIMEOUT_SECONDS
            return c
        except Exception:
            return None

    @staticmethod
    def load_prompt(prompt_file: str) -> str:
        p = PROMPTS_DIR / prompt_file
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
        return ""

    def invoke_json(
        self,
        *,
        prompt_file: str,
        user_payload: str,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
    ) -> Optional[Dict[str, Any]]:
        """Invokes shared GeminiClient with loaded prompt template and parses JSON output."""
        if not self.is_available:
            return None
        client = self._get_client()
        if client is None:
            return None

        system_prompt = self.load_prompt(prompt_file)
        in_toks = max(1, (len(system_prompt) + len(user_payload)) // 4)
        self.total_input_tokens += in_toks
        AGENT7_TOKENS_TOTAL.labels(direction="input").inc(in_toks)

        t0 = time.perf_counter()
        try:
            raw = client.generate_content(
                prompt=user_payload,
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        except Exception:
            return None
        finally:
            AGENT7_LLM_LATENCY_SECONDS.observe(time.perf_counter() - t0)

        if raw:
            out_toks = max(1, len(raw) // 4)
            self.total_output_tokens += out_toks
            AGENT7_TOKENS_TOTAL.labels(direction="output").inc(out_toks)

        return _parse_json_response(raw)
