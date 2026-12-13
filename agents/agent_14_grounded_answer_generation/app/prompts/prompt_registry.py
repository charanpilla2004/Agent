"""Immutable Prompt Version Registry & SHA-256 Integrity Hashing."""
import hashlib
from dataclasses import dataclass
from typing import Dict

from agents.agent_14_grounded_answer_generation.app.prompts.templates import (
    PROMPT_TEMPLATES,
    PromptTemplateSpec,
)


@dataclass(frozen=True)
class RegisteredPrompt:
    spec: PromptTemplateSpec
    prompt_hash: str


class PromptRegistry:
    """Resolves immutable prompt specs and SHA-256 digests without mutating versions."""

    def __init__(self) -> None:
        self._records: Dict[str, RegisteredPrompt] = {}
        for key, spec in PROMPT_TEMPLATES.items():
            combined = f"{spec.template_id}|{spec.version}|{spec.system_prompt}|{spec.developer_instructions}"
            digest = hashlib.sha256(combined.encode("utf-8")).hexdigest()
            self._records[key] = RegisteredPrompt(spec=spec, prompt_hash=digest)

    def get(self, profile: str) -> RegisteredPrompt:
        key = (profile or "factual_qa").strip().lower()
        return self._records.get(key, self._records["factual_qa"])

    def list_versions(self) -> Dict[str, Dict[str, str]]:
        return {
            k: {
                "template_id": rec.spec.template_id,
                "version": rec.spec.version,
                "prompt_hash": rec.prompt_hash,
            }
            for k, rec in self._records.items()
        }


prompt_registry = PromptRegistry()
