"""Stage 2: Strict Pydantic Request Schema Validation Service."""
from typing import Any
from pydantic import ValidationError

from agents.agent_05_query_intake_validation.app.core.exceptions import SchemaValidationError
from agents.agent_05_query_intake_validation.app.schemas.chat_request import ChatMessageRequest


class SchemaValidationService:
    """Validates raw JSON dicts against ChatMessageRequest and produces structured errors."""

    @staticmethod
    def validate_chat_request(payload: dict[str, Any]) -> ChatMessageRequest:
        """Validates incoming payload strictly using Pydantic v2."""
        try:
            return ChatMessageRequest.model_validate(payload)
        except ValidationError as exc:
            errors = exc.errors()
            formatted = []
            code = "INVALID_REQUEST_SCHEMA"
            for err in errors:
                err_type = err.get("type", "")
                loc = ".".join(str(x) for x in err.get("loc", ()))
                if err_type == "extra_forbidden":
                    code = "UNEXPECTED_FIELDS"
                elif err_type == "missing" and code == "INVALID_REQUEST_SCHEMA":
                    code = "MISSING_REQUIRED_FIELD"
                elif err_type in {"string_type", "none_required"} and code == "INVALID_REQUEST_SCHEMA":
                    code = "INVALID_FIELD_TYPE"
                formatted.append(
                    {
                        "field": loc or "body",
                        "type": err_type,
                        "message": err.get("msg", "Invalid value"),
                    }
                )
            raise SchemaValidationError(
                code=code,
                message="Request payload failed schema validation.",
                details={"validation_errors": formatted},
            ) from exc
