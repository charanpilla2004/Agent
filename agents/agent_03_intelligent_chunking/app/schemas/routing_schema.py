"""Content classification and chunking routing schemas."""
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import ChunkingStrategy


class ContentType(str, Enum):
    """Detected content type of a document block or segment."""
    PROSE = "prose"
    STRUCTURED_HEADING = "heading"
    TABLE = "table"
    CODE = "code"
    LIST = "list"
    KEY_VALUE = "key_value"


class RoutingDecision(BaseModel):
    """Decision produced by ContentTypeClassifier & StrategyRouter."""
    content_type: ContentType
    selected_strategy: ChunkingStrategy
    confidence: float = 1.0
    reason: str = ""
    suggested_chunk_size: int = 800
    suggested_overlap: int = 100

