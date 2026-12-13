"""Streaming cryptographic hashing and normalized content fingerprinting."""
import hashlib
from pathlib import Path
import re
import unicodedata
import zipfile


def calculate_file_hash(file_path: str | Path, algorithm: str = "sha256", chunk_size: int = 65536) -> str:
    """Calculates hash of a file efficiently by reading in chunks."""
    hasher = hashlib.new(algorithm)
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def calculate_bytes_hash(data: bytes, algorithm: str = "sha256") -> str:
    """Calculates hash of in-memory bytes."""
    return hashlib.new(algorithm, data).hexdigest()


def normalize_text_for_dedup(text: str) -> str:
    """Normalizes extracted text for deterministic cross-filename content deduplication."""
    if not text:
        return ""
    nfc = unicodedata.normalize("NFC", text)
    collapsed = re.sub(r"\s+", " ", nfc).strip().lower()
    return collapsed


def extract_text_preview_for_hash(file_path: str | Path, mime_type: str | None = None) -> str:
    """Best-effort fast text extraction to detect duplicate document content across filenames."""
    p = Path(file_path)
    ext = p.suffix.lower()
    mime = (mime_type or "").lower()

    try:
        if mime.startswith("text/") or ext in {".txt", ".csv", ".html", ".htm", ".md", ".json"}:
            raw = p.read_text(encoding="utf-8", errors="ignore")
            if ext in {".html", ".htm"} or "html" in mime:
                raw = re.sub(r"<[^>]+>", " ", raw)
            return raw

        if mime == "application/pdf" or ext == ".pdf":
            try:
                from pypdf import PdfReader
                reader = PdfReader(str(p))
                parts = [page.extract_text() or "" for page in reader.pages[:25]]
                joined = "\n".join(parts).strip()
                if joined:
                    return joined
            except Exception:
                pass
            try:
                import pdfplumber
                with pdfplumber.open(str(p)) as pdf:
                    parts = [page.extract_text() or "" for page in pdf.pages[:25]]
                    return "\n".join(parts).strip()
            except Exception:
                pass
            return ""

        if "wordprocessingml" in mime or ext == ".docx":
            with zipfile.ZipFile(str(p), "r") as zf:
                if "word/document.xml" in zf.namelist():
                    xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
                    return re.sub(r"<[^>]+>", " ", xml)
    except Exception:
        return ""

    return ""


def calculate_normalized_content_hash(
    file_path: str | Path, mime_type: str | None = None, min_chars: int = 20
) -> str | None:
    """Returns SHA-256 of normalized document text when >= min_chars, else None."""
    extracted = extract_text_preview_for_hash(file_path, mime_type=mime_type)
    normalized = normalize_text_for_dedup(extracted)
    if len(normalized) < min_chars:
        return None
    return calculate_bytes_hash(normalized.encode("utf-8"))

