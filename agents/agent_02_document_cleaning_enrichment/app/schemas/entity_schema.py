"""Schema definitions for entity extraction, resolution, and relationship triples."""
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class EntityCategory(str, Enum):
    ORGANIZATION = "ORGANIZATION"
    PERSON = "PERSON"
    LOCATION = "LOCATION"
    DATE = "DATE"
    MONEY = "MONEY"
    PERCENT = "PERCENT"
    INVOICE_NUMBER = "INVOICE_NUMBER"
    PURCHASE_ORDER = "PURCHASE_ORDER"
    TAX_ID = "TAX_ID"
    CONTRACT_ID = "CONTRACT_ID"
    PHONE = "PHONE"
    EMAIL = "EMAIL"
    PRODUCT = "PRODUCT"
    LAW = "LAW"
    QUANTITY = "QUANTITY"
    MISC = "MISC"


class ExtractedEntity(BaseModel):
    """An individual entity detected in raw document text."""
    text: str = Field(..., description="Surface text of the entity mention")
    type: EntityCategory = Field(..., description="Entity category/type")
    normalized_value: Optional[Any] = Field(None, description="Canonical normalized representation (e.g. ISO date, float amount)")
    page: int = Field(default=1, description="1-indexed page number")
    start_char: int = Field(default=0, description="Character start offset in page text")
    end_char: int = Field(default=0, description="Character end offset in page text")
    confidence: float = Field(default=0.90, ge=0.0, le=1.0, description="Extraction confidence score")
    extraction_method: str = Field(default="rule_pattern", description="Method used: spacy_ner, regex_rule, custom_pattern, or llm")
    source_text: Optional[str] = Field(None, description="Surrounding contextual sentence or snippet")
    verified: bool = Field(default=True, description="Whether entity passed quality verification")


class ResolvedEntity(BaseModel):
    """Canonical entity cluster grouping multiple surface mentions across document."""
    canonical_name: str = Field(..., description="Canonical representative name for this entity")
    type: EntityCategory = Field(..., description="Entity category")
    normalized_value: Optional[Any] = Field(None, description="Normalized value")
    aliases: list[str] = Field(default_factory=list, description="All observed variant surface forms")
    mention_count: int = Field(default=1, description="Total mentions in the document")
    pages: list[int] = Field(default_factory=list, description="Pages where this entity appeared")
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)


class RelationshipTriple(BaseModel):
    """Semantic Subject-Predicate-Object relationship extracted between entities."""
    subject: str = Field(..., description="Subject entity name")
    subject_type: str = Field(..., description="Category of subject")
    predicate: str = Field(..., description="Relationship verb/type (e.g., ISSUED_TO, BILLED_AMOUNT, GOVERNED_BY)")
    object: str = Field(..., description="Object entity name")
    object_type: str = Field(..., description="Category of object")
    confidence: float = Field(default=0.88, ge=0.0, le=1.0)
    context_snippet: Optional[str] = Field(None, description="Sentence asserting this relationship")

