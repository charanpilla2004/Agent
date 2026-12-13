"""FastAPI dependency injection providers."""
from typing import AsyncGenerator
from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from multi_agent_rag.services.agent_01_document_ingestion.app.core.file_validator import FileValidator
from multi_agent_rag.services.agent_01_document_ingestion.app.security.access_control import (
    AuthContext,
    get_current_auth,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.artifact_repository import (
    ArtifactRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import (
    get_db_session,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.object_storage import (
    get_storage_engine,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Provides async database session."""
    async for session in get_db_session():
        yield session


def get_auth(auth: AuthContext = Depends(get_current_auth)) -> AuthContext:
    """Provides tenant and caller authentication context."""
    return auth


def get_artifact_repo() -> ArtifactRepository:
    """Provides artifact repository."""
    return ArtifactRepository(storage=get_storage_engine())


def get_file_validator() -> FileValidator:
    """Provides file validator."""
    return FileValidator()

