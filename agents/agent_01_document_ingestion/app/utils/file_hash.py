"""Streaming cryptographic hashing for large files."""
import hashlib
from pathlib import Path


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

