"""Step 6: Vector Validation and Post-processing.
Executes numeric sanity checks, NaN/Inf detection, non-zero norms, and unit length gates.
"""
import math
from typing import List, Optional, Tuple


class VectorValidationError(ValueError):
    """Raised when an embedding vector fails mathematical or dimensional validation."""
    pass


class IndexValidator:
    """Enforces mathematical sanity and dimensionality invariants on vectors before upsertion."""

    def __init__(self, expected_dimension: int = 384):
        self.expected_dimension = expected_dimension

    def validate_vector(self, vector: List[float]) -> Tuple[bool, Optional[str]]:
        """Validates a single high-dimensional vector.
        
        Returns:
            Tuple[is_valid: bool, error_reason: Optional[str]]
        """
        # Gate 1: Dimensionality Check
        if len(vector) != self.expected_dimension:
            return False, f"Dimensionality mismatch: expected {self.expected_dimension}, got {len(vector)}"

        # Gate 2: Finite and Numerical Sanity Check (NaN / Inf)
        squared_sum = 0.0
        for idx, val in enumerate(vector):
            if math.isnan(val):
                return False, f"Vector contains NaN at index {idx}"
            if math.isinf(val):
                return False, f"Vector contains Inf at index {idx}"
            squared_sum += (val * val)

        # Gate 3: Non-zero norm check
        norm = math.sqrt(squared_sum)
        if norm < 1e-6:
            return False, f"Degenerate zero-vector detected: norm={norm:.8f}"

        # Gate 4: Unit length check (L2 unit norm: |norm - 1.0| <= 0.05)
        if abs(norm - 1.0) > 0.05:
            return False, f"Vector not unit normalized: norm={norm:.4f} (expected ~1.0)"

        return True, None

    def validate_batch(self, vectors: List[List[float]]) -> Tuple[bool, List[str]]:
        """Validates a batch of vectors, collecting all validation errors."""
        errors = []
        for idx, vec in enumerate(vectors):
            valid, err = self.validate_vector(vec)
            if not valid:
                errors.append(f"Vector {idx}: {err}")
        return len(errors) == 0, errors
