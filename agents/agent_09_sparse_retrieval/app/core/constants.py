"""Controlled Statuses, Indexing States, and Lexical Enums for Agent 9."""
from enum import Enum


class SparseRetrievalStatus(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    NO_RESULTS = "NO_RESULTS"
    FAILED = "FAILED"


class SparseIndexingStatus(str, Enum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    VALIDATING = "VALIDATING"
    INDEXED = "INDEXED"
    FAILED = "FAILED"


class IdentifierType(str, Enum):
    LEGAL_CLAUSE = "legal_clause"
    EMPLOYEE_ID = "employee_id"
    INVOICE_ID = "invoice_id"
    GSTIN = "gstin"
    PAN = "pan"
    PRODUCT_SKU = "product_sku"
    API_ENDPOINT = "api_endpoint"
    SOFTWARE_VERSION = "software_version"
    CUSTOM = "custom"


NEGATION_WORDS = frozenset({
    "no", "not", "nor", "never", "neither", "none", "nothing", "nowhere",
    "without", "except", "excluding", "unless", "cannot", "can't", "won't",
    "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "shouldn't", "wouldn't", "couldn't", "mustn't",
})

STANDARD_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "did",
    "do", "does", "for", "from", "had", "has", "have", "he", "her", "hers",
    "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "ours", "she", "so", "than", "that", "the",
    "their", "theirs", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "under", "up", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "with", "you",
    "your", "yours",
}) - NEGATION_WORDS
