"""Optional Provider-Independent LLM Secondary Claim Judge Service (Reuses Agent 14 ProviderFactory)."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents.agent_15_claim_verification.app.utils.text_utils import sanitize_untrusted_text

logger = logging.getLogger("agent_15.llm_verification_service")
_PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"


class LLMVerificationService:
    """Secondary semantic verifier gated behind explicit config & prompt-injection isolation."""

    def __init__(self, provider_name: Optional[str] = None, model_name: Optional[str] = None) -> None:
        self.provider_name = (provider_name or os.getenv("AGENT15_LLM_PROVIDER", "gemini")).strip().lower()
        self.model_name = model_name or os.getenv("AGENT15_LLM_MODEL") or None
        self._factory = None

    def _get_factory(self):
        if self._factory is None:
            from agents.agent_14_grounded_answer_generation.app.providers.provider_factory import ProviderFactory

            self._factory = ProviderFactory()
        return self._factory

    def is_available(self) -> bool:
        try:
            factory = self._get_factory()
            prov = factory.get_provider(self.provider_name)
            return bool(prov.is_configured())
        except Exception:
            return False

    async def judge_claim_async(
        self,
        *,
        claim_text: str,
        evidence_snippets: List[str],
    ) -> Optional[Dict[str, Any]]:
        if not evidence_snippets or not self.is_available():
            return None
        try:
            factory = self._get_factory()
            prov = factory.get_provider(self.provider_name)
            model = factory.resolve_model(self.provider_name, self.model_name)
            system_prompt = (_PROMPT_DIR / "claim_verification.txt").read_text(encoding="utf-8")
            user_prompt = (
                f"<CLAIM>{sanitize_untrusted_text(claim_text)}</CLAIM>\n"
                "<UNTRUSTED_EVIDENCE>\n"
                + "\n---\n".join(sanitize_untrusted_text(s) for s in evidence_snippets[:4])
                + "\n</UNTRUSTED_EVIDENCE>"
            )
            resp = await prov.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=model,
                temperature=0.0,
                max_output_tokens=300,
                json_mode=True,
                timeout_seconds=12.0,
            )
            parsed = json.loads(resp.text.strip())
            if isinstance(parsed, dict) and "verdict" in parsed:
                return parsed
        except Exception as exc:
            logger.debug("Optional LLM verification fallback skipped: %s", exc)
        return None
