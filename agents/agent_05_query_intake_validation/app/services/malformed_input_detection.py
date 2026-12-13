"""Stage 7: Deterministic Malformed Input Detection.
Separates syntactic/encoding malformation from semantic intent (e.g. prompt injection).
"""
import json
from typing import Any

from agents.agent_05_query_intake_validation.app.core.exceptions import MalformedInputError

# Disallowed C0/C1 control chars while allowing \t (0x09), \n (0x0A), \r (0x0D)
_FORBIDDEN_CONTROL_ORDS = {
    *range(0x00, 0x09),
    0x0B,
    0x0C,
    *range(0x0E, 0x20),
    0x7F,
    *range(0x80, 0xA0),
}


class MalformedInputDetector:
    """Performs deterministic checks for encoding, null bytes, control chars, and JSON integrity."""

    @staticmethod
    def parse_json_bytes(raw_body: bytes) -> Any:
        """Validates UTF-8 encoding and parses JSON object safely."""
        if b"\x00" in raw_body:
            raise MalformedInputError(
                code="NULL_BYTE_DETECTED",
                message="Request payload contains illegal null bytes.",
            )
        try:
            text = raw_body.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise MalformedInputError(
                code="UNSUPPORTED_ENCODING",
                message="Request body must be valid UTF-8.",
            ) from exc

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise MalformedInputError(
                code="MALFORMED_JSON",
                message="Request body is not valid JSON.",
                details={"line": exc.lineno, "column": exc.colno},
            ) from exc

        if not isinstance(parsed, dict):
            raise MalformedInputError(
                code="INVALID_JSON_STRUCTURE",
                message="JSON payload must be an object.",
            )
        return parsed

    @staticmethod
    def validate_text_safety(text: str, field_name: str = "message") -> None:
        """Detects lone UTF-8 surrogates, null bytes, and unexpected control characters.
        Syntactically valid prompt-injection text is intentionally preserved for downstream policy agents.
        """
        if not isinstance(text, str):
            raise MalformedInputError(
                code="INVALID_FIELD_TYPE",
                message=f"Field '{field_name}' must be a string.",
            )

        try:
            text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise MalformedInputError(
                code="UNSUPPORTED_ENCODING",
                message=f"Field '{field_name}' contains invalid Unicode surrogate characters.",
            ) from exc

        if "\x00" in text:
            raise MalformedInputError(
                code="NULL_BYTE_DETECTED",
                message=f"Field '{field_name}' contains an illegal null byte.",
            )

        bad_positions = [
            {"index": idx, "codepoint": f"U+{ord(ch):04X}"}
            for idx, ch in enumerate(text)
            if ord(ch) in _FORBIDDEN_CONTROL_ORDS
        ]
        if bad_positions:
            raise MalformedInputError(
                code="INVALID_CONTROL_CHARACTERS",
                message=f"Field '{field_name}' contains unexpected control characters.",
                details={"occurrences": bad_positions[:5]},
            )
