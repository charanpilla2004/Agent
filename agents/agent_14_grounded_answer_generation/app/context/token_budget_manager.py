"""Pre-Generation Prompt Token Headroom Verifier for Agent 14."""
import re
from dataclasses import dataclass
from typing import List

from agents.agent_14_grounded_answer_generation.app.providers.base import ProviderMessage


@dataclass
class BudgetCheckResult:
    fits: bool
    prompt_tokens: int
    reserved_output_tokens: int
    context_window: int


def count_prompt_tokens(messages: List[ProviderMessage]) -> int:
    total = 0
    for m in messages:
        pieces = re.findall(r"[A-Za-z0-9]{1,5}|[^\sA-Za-z0-9]", m.content or "")
        total += max(1, len(pieces)) + 4
    return total


class GenerationTokenBudgetManager:
    """Validates assembled prompt messages + output reserve against target provider context window."""

    @staticmethod
    def verify(*, messages: List[ProviderMessage], context_window: int, max_output_tokens: int) -> BudgetCheckResult:
        p_toks = count_prompt_tokens(messages)
        fits = (p_toks + max_output_tokens) <= context_window
        return BudgetCheckResult(
            fits=fits,
            prompt_tokens=p_toks,
            reserved_output_tokens=max_output_tokens,
            context_window=context_window,
        )
