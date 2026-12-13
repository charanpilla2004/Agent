"""Formula and mathematical expression LaTeX processor."""
import re


class FormulaProcessor:
    """Normalizes and validates mathematical LaTeX expressions."""

    @classmethod
    def normalize_latex(cls, raw_formula: str) -> str:
        """Standardizes LaTeX formula syntax and delimiters."""
        if not raw_formula:
            return ""

        formula = raw_formula.strip()

        # Remove duplicate enclosing dollar signs if present
        if formula.startswith("$$") and formula.endswith("$$"):
            formula = formula[2:-2].strip()
        elif formula.startswith("$") and formula.endswith("$"):
            formula = formula[1:-1].strip()

        # Normalize common LaTeX spaces and brackets
        formula = re.sub(r"\\left\s*\(", r"\\left(", formula)
        formula = re.sub(r"\\right\s*\)", r"\\right)", formula)

        return formula

    @classmethod
    def is_valid_latex(cls, formula: str) -> bool:
        """Basic validation for bracket and parenthesis balance."""
        stack = []
        pairs = {"{": "}", "(": ")", "[": "]"}
        for ch in formula:
            if ch in pairs:
                stack.append(pairs[ch])
            elif ch in pairs.values():
                if not stack or stack.pop() != ch:
                    return False
        return len(stack) == 0

