"""Object storage abstraction supporting MinIO / AWS S3 and Local Disk Storage."""
import io
import os
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from multi_agent_rag.services.agent_01_document_ingestion.app.config import settings
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.shared.common.errors import StorageError


class BaseObjectStorage(ABC):
    """Abstract interface for storing raw documents and extracted artifacts."""

    @abstractmethod
    def put_object(self, object_key: str, data: bytes | io.BytesIO, content_type: str = "application/octet-stream") -> str:
        """Stores object and returns its uri or path."""
        pass

    @abstractmethod
    def get_object(self, object_key: str) -> bytes:
        """Retrieves raw bytes of an object."""
        pass

    @abstractmethod
    def exists(self, object_key: str) -> bool:
        """Checks if object exists."""
        pass

    @abstractmethod
    def delete_object(self, object_key: str) -> bool:
        """Removes object from storage."""
        pass


class LocalDiskStorage(BaseObjectStorage):
    """Stores files on local file system under storage_data."""

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = base_dir or settings.storage_path
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, object_key: str) -> Path:
        clean_key = object_key.lstrip("/\\")
        full_path = (self.base_dir / clean_key).resolve()
        return full_path

    def put_object(self, object_key: str, data: bytes | io.BytesIO, content_type: str = "application/octet-stream") -> str:
        target = self._resolve_path(object_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            raw_bytes = data.getvalue() if isinstance(data, io.BytesIO) else data
            with open(target, "wb") as f:
                f.write(raw_bytes)
            return str(target)
        except Exception as e:
            raise StorageError(f"Failed to write object {object_key} to disk: {e}")

    def get_object(self, object_key: str) -> bytes:
        target = self._resolve_path(object_key)
        if not target.exists():
            raise StorageError(f"Object {object_key} does not exist at {target}")
        try:
            with open(target, "rb") as f:
                return f.read()
        except Exception as e:
            raise StorageError(f"Failed to read object {object_key} from disk: {e}")

    def exists(self, object_key: str) -> bool:
        return self._resolve_path(object_key).exists()

    def delete_object(self, object_key: str) -> bool:
        target = self._resolve_path(object_key)
        if target.exists():
            target.unlink()
            return True
        return False


class S3MinioStorage(BaseObjectStorage):
    """S3 / MinIO compatible object store implementation."""

    def __init__(self):
        try:
            import boto3
            self.s3_client = boto3.client(
                "s3",
                endpoint_url=settings.S3_ENDPOINT_URL,
                aws_access_key_id=settings.S3_ACCESS_KEY,
                aws_secret_access_key=settings.S3_SECRET_KEY,
                region_name=settings.S3_REGION,
            )
            self.bucket_name = settings.S3_BUCKET_NAME
            self._ensure_bucket()
        except Exception as e:
            logger.warning("Could not initialize S3 client: %s. Falling back to local storage.", e)
            self.s3_client = None

    def _ensure_bucket(self) -> None:
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
        except Exception:
            try:
                self.s3_client.create_bucket(Bucket=self.bucket_name)
            except Exception as ex:
                logger.warning("Bucket creation failed: %s", ex)

    def put_object(self, object_key: str, data: bytes | io.BytesIO, content_type: str = "application/octet-stream") -> str:
        if not self.s3_client:
            raise StorageError("S3 Client is not initialized")
        try:
            body = data.getvalue() if isinstance(data, io.BytesIO) else data
            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=object_key,
                Body=body,
                ContentType=content_type,
            )
            return f"s3://{self.bucket_name}/{object_key}"
        except Exception as e:
            raise StorageError(f"Failed to put S3 object {object_key}: {e}")

    def get_object(self, object_key: str) -> bytes:
        if not self.s3_client:
            raise StorageError("S3 Client is not initialized")
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=object_key)
            return response["Body"].read()
        except Exception as e:
            raise StorageError(f"Failed to get S3 object {object_key}: {e}")

    def exists(self, object_key: str) -> bool:
        if not self.s3_client:
            return False
        try:
            self.s3_client.head_object(Bucket=self.bucket_name, Key=object_key)
            return True
        except Exception:
            return False

    def delete_object(self, object_key: str) -> bool:
        if not self.s3_client:
            return False
        try:
            self.s3_client.delete_object(Bucket=self.bucket_name, Key=object_key)
            return True
        except Exception:
            return False


def get_storage_engine() -> BaseObjectStorage:
    """Factory returning configured storage engine (S3 or LocalDisk)."""
    if settings.USE_S3:
        try:
            s3 = S3MinioStorage()
            if s3.s3_client:
                return s3
        except Exception as e:
            logger.warning("Failed to initialize S3 storage: %s. Using local disk.", e)
    return LocalDiskStorage()

