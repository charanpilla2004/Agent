"""Section 20D: Output Safety Validator Detecting Secret/Credential & Tenant Data Leakage."""
import re
from typing import List, Tuple

_SECRET_LEAK_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|gsk_[A-Za-z0-9]{20,}|"
    r"Bearer\s+[A-Za-z0-9._-]{20,}|-----BEGIN (?:RSA |EC )?PRIVATE KEY-----)",
    re.IGNORECASE,
)


class OutputSafetyValidator:
    """Verifies generated answers & citations contain no leaked secrets or unauthorized tenant markers."""

    @staticmethod
    def validate(*, answer_text: str, cited_chunk_ids: List[str], allowed_chunk_ids: set[str]) -> Tuple[bool, List[str]]:
        issues: List[str] = []
        if _SECRET_LEAK_RE.search(answer_text or ""):
            issues.append("Potential credential or API key pattern detected in generated output.")
        for cid in cited_chunk_ids:
            if cid not in allowed_chunk_ids:
                issues.append(f"Unauthorized or unknown citation reference '{cid}' detected in output.")
        return len(issues) == 0, issues
