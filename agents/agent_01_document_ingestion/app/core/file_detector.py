"""MIME type and file format detector utilizing file magic bytes and extensions."""
import mimetypes
from pathlib import Path


class FileDetector:
    """Accurately identifies MIME type and format from binary signatures."""

    MAGIC_SIGNATURES: dict[bytes, str] = {
        b"%PDF-": "application/pdf",
        b"PK\x03\x04": "application/zip",  # Office OpenXML (docx, xlsx, pptx) or zip
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1": "application/msword",  # Legacy MS Office
        b"\x89PNG\r\n\x1a\n": "image/png",
        b"\xff\xd8\xff": "image/jpeg",
        b"GIF87a": "image/gif",
        b"GIF89a": "image/gif",
        b"II*\x00": "image/tiff",
        b"MM\x00*": "image/tiff",
        b"BM": "image/bmp",
        b"RIFF": "image/webp",
    }

    @classmethod
    def detect_mime_type(cls, file_path: Path, filename_hint: str | None = None) -> str:
        """Determines the true MIME type using file signature and fallback heuristics."""
        # 1. Read first bytes for signature
        with open(file_path, "rb") as f:
            header = f.read(32)

        for signature, mime in cls.MAGIC_SIGNATURES.items():
            if header.startswith(signature):
                # Disambiguate ZIP packages (DOCX, PPTX, XLSX)
                if mime == "application/zip":
                    ext = (filename_hint or file_path.name).lower()
                    if ext.endswith(".docx"):
                        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    if ext.endswith(".xlsx"):
                        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    if ext.endswith(".pptx"):
                        return "application/vnd.openxmlformats-officedocument.presentationml.presentation"
                return mime

        # 2. Try filetype package if installed
        try:
            import filetype
            kind = filetype.guess(str(file_path))
            if kind is not None:
                return kind.mime
        except Exception:
            pass

        # 3. Fallback to mimetypes based on filename
        guessed_type, _ = mimetypes.guess_type(filename_hint or str(file_path))
        if guessed_type:
            return guessed_type

        # 4. Check if plain text / html / csv
        try:
            with open(file_path, "r", encoding="utf-8", errors="strict") as tf:
                snippet = tf.read(1024)
                if "<html" in snippet.lower() or "<!doctype html" in snippet.lower():
                    return "text/html"
                if "," in snippet or "\t" in snippet:
                    return "text/csv"
                return "text/plain"
        except Exception:
            pass

        return "application/octet-stream"

