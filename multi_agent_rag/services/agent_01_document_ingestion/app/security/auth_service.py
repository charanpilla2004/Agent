"""Authentication and Security Token Services.

Provides secure password hashing via bcrypt (with PBKDF2 fallback) and
cryptographically signed HS256 JWT access tokens without external C-extension dependencies.
"""
from datetime import datetime, timedelta, timezone
import base64
import hashlib
import hmac
import json
import secrets
from typing import Any

from multi_agent_rag.services.agent_01_document_ingestion.app.config import settings
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger

# Secret key for JWT signing; defaults to settings.SECRET_KEY or fallback
JWT_SECRET_KEY = getattr(settings, "SECRET_KEY", "rag_super_secret_jwt_hmac_signing_key_2026")
JWT_ALGORITHM = "HS256"
DEFAULT_TOKEN_EXPIRE_HOURS = 24

try:
    import bcrypt
    _HAS_BCRYPT = True
except ImportError:
    _HAS_BCRYPT = False


def hash_password(password: str) -> str:
    """Hashes a plaintext password using bcrypt or pbkdf2."""
    if _HAS_BCRYPT:
        salt = bcrypt.gensalt(rounds=12)
        return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")
    
    salt_hex = secrets.token_hex(16)
    hashed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 100000).hex()
    return f"pbkdf2${salt_hex}${hashed}"


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifies a plaintext password against a stored hashed password."""
    if not hashed_password or not plain_password:
        return False

    if hashed_password.startswith(("$2a$", "$2b$", "$2y$")) and _HAS_BCRYPT:
        try:
            return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
        except Exception as e:
            logger.warning("Bcrypt check error: %s", e)
            return False

    if hashed_password.startswith("pbkdf2$"):
        try:
            parts = hashed_password.split("$")
            if len(parts) == 3:
                salt_hex = parts[1]
                expected_hash = parts[2]
                computed = hashlib.pbkdf2_hmac(
                    "sha256",
                    plain_password.encode("utf-8"),
                    salt_hex.encode("utf-8"),
                    100000,
                ).hex()
                return hmac.compare_digest(computed, expected_hash)
        except Exception as e:
            logger.warning("PBKDF2 check error: %s", e)
            return False

    # Direct constant-time string comparison for mock/demo dev seeds if any
    return hmac.compare_digest(plain_password, hashed_password)


def _b64_url_encode(data: bytes) -> str:
    """Base64 URL-safe encode without padding."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("utf-8")


def _b64_url_decode(data: str) -> bytes:
    """Base64 URL-safe decode with padding restoration."""
    padding = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("utf-8"))


def create_access_token(payload: dict[str, Any], expires_delta: timedelta | None = None) -> str:
    """Generates an RFC 7519 compliant HS256 signed JWT token."""
    to_encode = payload.copy()
    now = datetime.now(timezone.utc)
    
    if expires_delta:
        expire = now + expires_delta
    else:
        expire = now + timedelta(hours=DEFAULT_TOKEN_EXPIRE_HOURS)

    to_encode.update({
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    })

    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    header_b64 = _b64_url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64_url_encode(json.dumps(to_encode, separators=(",", ":")).encode("utf-8"))

    signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
    signature = hmac.new(JWT_SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
    signature_b64 = _b64_url_encode(signature)

    return f"{header_b64}.{payload_b64}.{signature_b64}"


def decode_access_token(token: str) -> dict[str, Any] | None:
    """Validates and decodes an HS256 signed JWT token."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None

        header_b64, payload_b64, signature_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
        expected_sig = hmac.new(JWT_SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64_url_decode(signature_b64)

        if not hmac.compare_digest(expected_sig, actual_sig):
            logger.warning("Invalid JWT signature received.")
            return None

        payload_bytes = _b64_url_decode(payload_b64)
        payload = json.loads(payload_bytes.decode("utf-8"))

        # Check expiration
        exp = payload.get("exp")
        if exp and exp < datetime.now(timezone.utc).timestamp():
            logger.info("JWT token has expired.")
            return None

        return payload
    except Exception as e:
        logger.warning("Failed to decode token: %s", e)
        return None

