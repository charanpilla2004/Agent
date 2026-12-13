"""Controlled constants and enums for Agent 7."""
from enum import Enum


class QueryIntentLabel(str, Enum):
    FACTUAL = "FACTUAL"
    EXPLANATORY = "EXPLANATORY"
    COMPARATIVE = "COMPARATIVE"
    PROCEDURAL = "PROCEDURAL"
    NUMERICAL = "NUMERICAL"
    ANALYTICAL = "ANALYTICAL"
    CONDITIONAL = "CONDITIONAL"
    MULTI_PART = "MULTI_PART"


class QueryComplexityLevel(str, Enum):
    SIMPLE = "simple"
    COMPOUND = "compound"
    COMPLEX = "complex"
    MULTI_HOP = "multi_hop"
    AMBIGUOUS = "ambiguous"
    CONTEXT_DEPENDENT = "context_dependent"


class TransformationMethod(str, Enum):
    ORIGINAL = "original"
    REWRITTEN = "rewritten"
    EXPANDED = "expanded"
    MULTI_QUERY = "multi_query"
    DECOMPOSED = "decomposed"
    FOLLOWUP_RESOLVED = "followup_resolved"
    MULTI_HOP = "multi_hop"
    HYDE = "hyde"


class TransformedQueryType(str, Enum):
    ORIGINAL = "original"
    SEMANTIC_DENSE = "semantic_dense"
    LEXICAL_SPARSE = "lexical_sparse"
    HYBRID = "hybrid"
    ATOMIC_SUBQUERY = "atomic_subquery"
    HOP_STEP = "hop_step"
    HYDE_HYPOTHETICAL = "hyde_hypothetical"


class LifecycleStatus(str, Enum):
    GENERATED = "generated"
    VALIDATED = "validated"
    SELECTED = "selected"
    EXECUTED = "executed"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class TechniqueState(str, Enum):
    REQUIRED = "required"
    ELIGIBLE = "eligible"
    ENABLED = "enabled"
    EXECUTED = "executed"
    SKIPPED = "skipped"


SUPPORTED_RETRIEVAL_MODES = {"Dense", "Sparse", "Hybrid", "Semantic", "Lexical"}
