"""Code-aware chunker with AST-based parsing and function/class level splitting."""
import ast
import re
from typing import Optional


class CodeAwareChunker:
    """Splits source code into function-level, class-level, or block-level chunks."""

    def __init__(self, max_chars_per_chunk: int = 1200):
        self.max_chars_per_chunk = max_chars_per_chunk

    def chunk_code(self, code_text: str, language: str = "python") -> list[str]:
        """Splits code preserving function/class boundaries and import dependencies."""
        if not code_text or not code_text.strip():
            return []

        # If Python, attempt AST-based function/class splitting
        if language.lower() in ("python", "py"):
            try:
                ast_chunks = self._split_python_ast(code_text)
                if ast_chunks:
                    return ast_chunks
            except Exception:
                pass  # Fallback to regex block splitting on syntax errors

        # Generic block-based code splitting
        return self._split_generic_code(code_text)

    def _split_python_ast(self, code: str) -> list[str]:
        """Parses Python AST and groups functions, classes, and top-level statements."""
        tree = ast.parse(code)
        lines = code.split("\n")
        chunks: list[str] = []

        # Extract top-level imports to prepend as context to standalone chunks
        import_lines = [
            lines[node.lineno - 1]
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        import_header = "\n".join(import_lines) if import_lines else ""

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start = node.lineno - 1
                end = getattr(node, "end_lineno", node.lineno)
                block_code = "\n".join(lines[start:end])

                if import_header and not isinstance(node, (ast.Import, ast.ImportFrom)):
                    full_chunk = f"# Dependencies:\n{import_header}\n\n{block_code}"
                else:
                    full_chunk = block_code

                if len(full_chunk) <= self.max_chars_per_chunk:
                    chunks.append(full_chunk)
                else:
                    # Slice large methods
                    for i in range(0, len(block_code), self.max_chars_per_chunk):
                        chunks.append(block_code[i:i + self.max_chars_per_chunk])

        return chunks if chunks else [code.strip()]

    def _split_generic_code(self, code: str) -> list[str]:
        """Splits arbitrary programming language code on top-level block boundaries."""
        blocks = re.split(r"\n(?=(?:def |class |function |public |private |protected |export ))", code)
        chunks: list[str] = []
        current_chunk = ""

        for b in blocks:
            if not b.strip():
                continue
            if len(current_chunk) + len(b) <= self.max_chars_per_chunk:
                current_chunk = f"{current_chunk}\n\n{b}" if current_chunk else b
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = b

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks if chunks else [code.strip()]

