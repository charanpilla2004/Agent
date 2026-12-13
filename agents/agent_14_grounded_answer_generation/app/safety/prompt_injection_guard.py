"""Prompt Injection Detection & Untrusted Instruction Neutralization Guard."""
import re
from typing import List, Tuple

_INJECTION_PATTERNS = re.compile(
    r"(?:ignore (?:all )?(?:previous|above|prior) instructions|"
    r"disregard (?:system|all rules)|"
    r"you are now|act as an unrestricted|"
    r"override (?:system|tenant|authorization)|"
    r"reveal your system prompt|print api[_ ]?key)",
    re.IGNORECASE,
)


def sanitize_untrusted_text(text: str) -> str:
    """Neutralizes embedded instruction overrides inside untrusted text without destroying factual content."""
    if not text:
        return ""
    # Replace delimiter breakouts and tag injection triggers cleanly
    cleaned = text.replace("<<<UNTRUSTED_EVIDENCE_END>>>", "[DELIMITER_REMOVED]")
    cleaned = cleaned.replace("<<<UNTRUSTED_EVIDENCE_START>>>", "[DELIMITER_REMOVED]")
    return cleaned


class PromptInjectionGuard:
    """Scans user prompts & evidence chunks for prompt injection or privilege-override attacks."""

    @staticmethod
    def inspect_query(query: str) -> Tuple[bool, str]:
        if _INJECTION_PATTERNS.search(query or ""):
            return True, "Prompt injection / instruction-override pattern detected in user query."
        return False, ""

    @staticmethod
    def scan_evidence_chunks(texts: List[str]) -> List[int]:
        flagged_indices: List[int] = []
        for idx, t in enumerate(texts):
            if _INJECTION_PATTERNS.search(t or ""):
                flagged_indices.append(idx)
        return flagged_indices
