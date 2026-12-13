"""Tenant-Isolated Cache Keys & Deterministic Content Hashing Utilities."""
import hashlib


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def make_verification_cache_key(
    *,
    tenant_id: str,
    claim_text: str,
    evidence_hash: str,
    document_version: int | None,
    model_version: str,
) -> str:
    """Builds a strict tenant-bound cache key so cached verdicts never cross tenant or version boundaries."""
    raw = f"{tenant_id.strip()}|{sha256_text(claim_text)}|{evidence_hash}|{document_version or 0}|{model_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
