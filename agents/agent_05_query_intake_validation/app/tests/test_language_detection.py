"""Tests for Stage 6: Deterministic Language Detection."""
import pytest
from agents.agent_05_query_intake_validation.app.core.exceptions import UnsupportedLanguageError
from agents.agent_05_query_intake_validation.app.services.language_detection import (
    LanguageDetectionService,
)


def test_english_detection():
    svc = LanguageDetectionService(supported_languages={"en", "hi"})
    res = svc.detect("What is our annual leave policy for full time employees?")
    assert res.language == "en"
    assert res.language_status == "SUPPORTED"


def test_hindi_devanagari_detection():
    svc = LanguageDetectionService(supported_languages={"en", "hi"})
    res = svc.detect("हमारी वार्षिक छुट्टी नीति क्या है?")
    assert res.language == "hi"
    assert res.language_status == "SUPPORTED"


def test_mixed_language_detection_not_rejected():
    svc = LanguageDetectionService(supported_languages={"en", "hi"}, allow_mixed=True)
    res = svc.detect("Please explain our छुट्टी नीति for 2026")
    assert res.language_status == "MIXED_SUPPORTED"
    assert "hi" in res.detected_languages and "en" in res.detected_languages


def test_short_query_marked_unknown_without_false_classification():
    svc = LanguageDetectionService(supported_languages={"en", "hi"}, min_detect_chars=8)
    res = svc.detect("API?")
    assert res.language_status == "UNKNOWN"
    assert res.language == "und"


def test_unsupported_language_rejected_when_configured():
    svc = LanguageDetectionService(supported_languages={"en", "hi"}, reject_unsupported=True)
    with pytest.raises(UnsupportedLanguageError) as exc:
        svc.detect("Quelle est notre politique de congé annuel pour les employés?")
    assert exc.value.code == "UNSUPPORTED_LANGUAGE"


def test_detector_failure_handled_gracefully(monkeypatch):
    svc = LanguageDetectionService(supported_languages={"en", "hi"})
    monkeypatch.setattr(svc, "_raw_detect", lambda _: (_ for _ in ()).throw(RuntimeError("detector crash")))
    res = svc.detect("What is our leave policy?")
    assert res.language_status == "UNKNOWN"
