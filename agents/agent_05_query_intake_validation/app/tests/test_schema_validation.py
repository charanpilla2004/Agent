"""Tests for Stage 2: Strict Pydantic Request Schema Validation."""
import pytest
from agents.agent_05_query_intake_validation.app.core.exceptions import SchemaValidationError
from agents.agent_05_query_intake_validation.app.services.schema_validation import (
    SchemaValidationService,
)


def test_valid_chat_request():
    req = SchemaValidationService.validate_chat_request({
        "conversation_id": "CONV-101",
        "session_id": "SESSION-101",
        "message": "What is our leave policy?",
    })
    assert req.conversation_id == "CONV-101"
    assert req.session_id == "SESSION-101"
    assert req.message == "What is our leave policy?"


@pytest.mark.parametrize("missing_field", ["conversation_id", "session_id", "message"])
def test_missing_required_fields(missing_field):
    payload = {
        "conversation_id": "CONV-101",
        "session_id": "SESSION-101",
        "message": "Hello?",
    }
    del payload[missing_field]
    with pytest.raises(SchemaValidationError) as exc:
        SchemaValidationService.validate_chat_request(payload)
    assert exc.value.code == "MISSING_REQUIRED_FIELD"


def test_unexpected_fields_rejected():
    with pytest.raises(SchemaValidationError) as exc:
        SchemaValidationService.validate_chat_request({
            "conversation_id": "CONV-101",
            "session_id": "SESSION-101",
            "message": "Hello",
            "tenant_id": "forged_tenant",
            "user_id": "forged_user",
        })
    assert exc.value.code == "UNEXPECTED_FIELDS"


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"conversation_id": "CONV-101", "session_id": "SESSION-101", "message": None},
        {"conversation_id": "CONV-101", "session_id": "SESSION-101", "message": 12345},
        {"conversation_id": "CONV-101", "session_id": "SESSION-101", "message": ["hello"]},
        {"conversation_id": 101, "session_id": "SESSION-101", "message": "hello"},
        {"conversation_id": "CONV 101!!", "session_id": "SESSION-101", "message": "hello"},
        {"conversation_id": "x", "session_id": "SESSION-101", "message": "hello"},
    ],
)
def test_invalid_field_types_and_identifiers(bad_payload):
    with pytest.raises(SchemaValidationError):
        SchemaValidationService.validate_chat_request(bad_payload)
