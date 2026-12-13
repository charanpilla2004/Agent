"""Controlled statuses, search strategies, and retrieval enums for Agent 8."""
from enum import Enum


class RetrievalStatus(str, Enum):
    SUCCESS = "SUCCESS"
    NO_RESULTS = "NO_RESULTS"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    ACCESS_DENIED = "ACCESS_DENIED"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    EMBEDDING_FAILED = "EMBEDDING_FAILED"
    COLLECTION_NOT_FOUND = "COLLECTION_NOT_FOUND"
    RETRIEVAL_FAILED = "RETRIEVAL_FAILED"
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"
    TIMEOUT = "TIMEOUT"


class DistanceMetric(str, Enum):
    COSINE = "Cosine"
    DOT = "Dot"
    EUCLIDEAN = "Euclidean"


class SearchMode(str, Enum):
    APPROXIMATE = "approximate"
    EXACT = "exact"


class RepresentationMode(str, Enum):
    CHILD = "child"
    PARENT = "parent"
    CHILD_WITH_PARENT = "child_with_parent"
    TABLE = "table"
    CODE = "code"
    SECTION = "section"
    SUMMARY = "summary"


SUPPORTED_FILTER_OPERATORS = {"eq", "in", "nin", "gte", "lte", "gt", "lt"}
