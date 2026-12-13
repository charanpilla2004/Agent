"""Tests for Stage 5: Empty Query, Character Bounds & Token Length Validation."""
import pytest
from agents.agent_05_query_intake_validation.app.core.exceptions import QueryLengthError
from agents.agent_05_query_intake_validation.app.services.query_length_validation import (
    QueryLengthValidationService,
)


@pytest.mark.parametrize("empty_msg", ["", "   ", "\t\n  "])
def test_empty_and_whitespace_rejected(empty_msg):
    svc = QueryLengthValidationService()
    with pytest.raises(QueryLengthError) as exc:
        svc.validate(empty_msg)
    assert exc.value.code == "EMPTY_QUERY"


def test_char_limit_enforced_without_truncation():
    svc = QueryLengthValidationService(min_chars=2, max_chars=20, max_tokens=50)
    with pytest.raises(QueryLengthError) as exc:
        svc.validate("A" * 21)
    assert exc.value.code == "QUERY_TOO_LONG"


def test_token_limit_enforced_without_truncation():
    svc = QueryLengthValidationService(min_chars=1, max_chars=5000, max_tokens=5)
    with pytest.raises(QueryLengthError) as exc:
        svc.validate("one two three four five six seven eight")
    assert exc.value.code == "QUERY_TOKEN_LIMIT_EXCEEDED"


def test_valid_length_passes():
    svc = QueryLengthValidationService(min_chars=1, max_chars=100, max_tokens=50)
    chars, tokens = svc.validate("What is our leave policy?")
    assert chars == 25
    assert tokens >= 5
