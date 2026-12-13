"""Pydantic v2 Query Analysis schemas (Intent, Complexity, Ambiguity, Entities, Keywords)."""
from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    QueryComplexityLevel,
    QueryIntentLabel,
)


class IntentScore(BaseModel):
    label: QueryIntentLabel
    confidence: float = Field(..., ge=0.0, le=1.0)


class IntentAnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_intent: QueryIntentLabel
    labels: List[IntentScore] = Field(default_factory=list)
    overall_confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str = ""
    method: str = "hybrid"


class ComplexityAnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: QueryComplexityLevel
    score: float = Field(..., ge=0.0, le=1.0)
    signals: List[str] = Field(default_factory=list)
    upstream_conflict_detected: bool = False
    conflict_resolution_note: Optional[str] = None


class AmbiguityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_ambiguous: bool = False
    ambiguity_level: str = "low"  # low | medium | high
    detected_issues: List[str] = Field(default_factory=list)
    ambiguous_pronouns: List[str] = Field(default_factory=list)
    ambiguous_acronyms: List[str] = Field(default_factory=list)
    missing_time_period: bool = False
    clarification_questions: List[str] = Field(default_factory=list)


class ExtractedEntityItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_type: str
    original_value: str
    normalized_value: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    source_method: str = "deterministic"


class KeywordExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exact_keywords: List[str] = Field(default_factory=list)
    semantic_keywords: List[str] = Field(default_factory=list)
    domain_terms: List[str] = Field(default_factory=list)
    acronyms: List[str] = Field(default_factory=list)
    keyword_scores: Dict[str, float] = Field(default_factory=dict)


class QueryAnalysisBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: IntentAnalysisResult
    complexity: ComplexityAnalysisResult
    ambiguity: AmbiguityReport
    entities: List[ExtractedEntityItem] = Field(default_factory=list)
    keywords: KeywordExtractionResult
