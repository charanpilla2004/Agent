"""Unit tests for file validator and security sanity checks."""
import tempfile
from pathlib import Path

try:
    import pytest
except ImportError:
    from contextlib import contextmanager
    class PytestMock:
        @staticmethod
        @contextmanager
        def raises(expected_exception, match=None):
            try:
                yield
            except expected_exception as e:
                if match and match not in str(e):
                    raise AssertionError(f"Expected '{match}' in exception, got '{e}'")
            else:
                raise AssertionError(f"Expected {expected_exception} was not raised")
    pytest = PytestMock()

from multi_agent_rag.services.agent_01_document_ingestion.app.core.file_validator import FileValidator
from multi_agent_rag.shared.common.errors import UnsupportedFileTypeError, ValidationError


def test_validator_rejects_empty_file():
    validator = FileValidator()
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        with pytest.raises(ValidationError, match="empty"):
            validator.validate(Path(f.name), original_filename="test.pdf")


def test_validator_rejects_unsupported_extension():
    validator = FileValidator()
    with tempfile.NamedTemporaryFile(suffix=".exe") as f:
        f.write(b"dummy executable content")
        f.flush()
        with pytest.raises(UnsupportedFileTypeError):
            validator.validate(Path(f.name), original_filename="malware.exe")


def test_validator_accepts_valid_pdf():
    validator = FileValidator()
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(b"%PDF-1.4\n%test pdf content")
        f.flush()
        mime = validator.validate(Path(f.name), original_filename="sample.pdf")
        assert mime == "application/pdf"
