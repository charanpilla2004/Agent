"""Tests for Stage 4 & 9: Query Normalization & Original Query Preservation."""
import unicodedata
from agents.agent_05_query_intake_validation.app.services.query_normalization import (
    NormalizationPolicy,
    QueryNormalizationService,
)


def test_nfc_normalization_and_original_preserved():
    svc = QueryNormalizationService()
    raw = "  Cafe\u0301   policy   for  \t employees?  "
    orig, norm = svc.normalize(raw)
    assert orig == raw
    assert unicodedata.is_normalized("NFC", norm)
    assert norm == "Café policy for employees?"


def test_multiline_and_punctuation_preserved():
    svc = QueryNormalizationService(NormalizationPolicy(preserve_line_breaks=True, collapse_whitespace=True))
    raw = "Compare two clauses:\r\n  1) Leave policy — annual;\r\n\r\n\r\n  2) Sick leave!"
    orig, norm = svc.normalize(raw)
    assert orig == raw
    assert norm == "Compare two clauses:\n1) Leave policy — annual;\n\n2) Sick leave!"


def test_multilingual_hindi_preserved():
    svc = QueryNormalizationService()
    raw = "  हमारी   छुट्टी   नीति क्या है?  "
    orig, norm = svc.normalize(raw)
    assert orig == raw
    assert norm == "हमारी छुट्टी नीति क्या है?"
    assert unicodedata.is_normalized("NFC", norm)
