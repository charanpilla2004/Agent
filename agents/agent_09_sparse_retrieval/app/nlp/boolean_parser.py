"""Safe Boolean & Quoted Phrase Recursive-Descent Query Parser (AND / OR / NOT)."""
from dataclasses import dataclass
import re
from typing import List, Optional, Set, Tuple


class BooleanNode:
    pass


@dataclass(frozen=True)
class TermNode(BooleanNode):
    term: str


@dataclass(frozen=True)
class PhraseNode(BooleanNode):
    phrase: str


@dataclass(frozen=True)
class NotNode(BooleanNode):
    child: BooleanNode


@dataclass(frozen=True)
class AndNode(BooleanNode):
    left: BooleanNode
    right: BooleanNode


@dataclass(frozen=True)
class OrNode(BooleanNode):
    left: BooleanNode
    right: BooleanNode


_TOKEN_SPEC = re.compile(
    r'"([^"]+)"'
    r"|(\()"
    r"|(\))"
    r"|\b(AND|OR|NOT)\b"
    r"|([^\s()\"]+)"
)


class SafeBooleanQueryParser:
    """Parses user AND/OR/NOT/quoted-phrase syntax safely without raw DSL injection."""

    @staticmethod
    def tokenize(query: str) -> List[Tuple[str, str]]:
        tokens: List[Tuple[str, str]] = []
        for m in _TOKEN_SPEC.finditer(query or ""):
            if m.group(1) is not None:
                tokens.append(("PHRASE", m.group(1).strip()))
            elif m.group(2) is not None:
                tokens.append(("LPAREN", "("))
            elif m.group(3) is not None:
                tokens.append(("RPAREN", ")"))
            elif m.group(4) is not None:
                tokens.append((m.group(4), m.group(4)))
            elif m.group(5) is not None:
                # Reject unsafe Elasticsearch/JSON injection characters cleanly
                cleaned = re.sub(r"[{}\[\]\\;]", "", m.group(5))
                if cleaned:
                    tokens.append(("TERM", cleaned))
        return tokens

    @classmethod
    def parse(cls, query: str) -> Tuple[Optional[BooleanNode], List[str], bool]:
        """Returns (AST_or_None, extracted_exact_phrases, has_explicit_boolean_ops)."""
        tokens = cls.tokenize(query)
        phrases = [val for kind, val in tokens if kind == "PHRASE" and val]
        has_ops = any(kind in {"AND", "OR", "NOT"} for kind, _ in tokens)
        if not tokens or not has_ops:
            return None, phrases, False

        pos = [0]

        def peek() -> Tuple[str, str] | None:
            return tokens[pos[0]] if pos[0] < len(tokens) else None

        def consume() -> Tuple[str, str]:
            tok = tokens[pos[0]]
            pos[0] += 1
            return tok

        def parse_expr() -> BooleanNode | None:
            node = parse_and()
            while (nxt := peek()) is not None and nxt[0] == "OR":
                consume()
                rhs = parse_and()
                if node is not None and rhs is not None:
                    node = OrNode(left=node, right=rhs)
            return node

        def parse_and() -> BooleanNode | None:
            node = parse_not()
            while (nxt := peek()) is not None and nxt[0] not in {"OR", "RPAREN"}:
                if nxt[0] == "AND":
                    consume()
                rhs = parse_not()
                if node is not None and rhs is not None:
                    node = AndNode(left=node, right=rhs)
            return node

        def parse_not() -> BooleanNode | None:
            if (nxt := peek()) is not None and nxt[0] == "NOT":
                consume()
                child = parse_primary()
                return NotNode(child=child) if child is not None else None
            return parse_primary()

        def parse_primary() -> BooleanNode | None:
            nxt = peek()
            if nxt is None:
                return None
            kind, val = nxt
            if kind == "LPAREN":
                consume()
                inner = parse_expr()
                if peek() and peek()[0] == "RPAREN":  # type: ignore[index]
                    consume()
                return inner
            if kind == "PHRASE":
                consume()
                return PhraseNode(phrase=val)
            if kind == "TERM":
                consume()
                return TermNode(term=val)
            consume()
            return None

        try:
            ast = parse_expr()
            return ast, phrases, True
        except Exception:
            return None, phrases, False

    @classmethod
    def evaluate(cls, node: BooleanNode, *, doc_text_lower: str, doc_tokens: Set[str]) -> bool:
        if isinstance(node, TermNode):
            return node.term.lower() in doc_tokens
        if isinstance(node, PhraseNode):
            return node.phrase.lower() in doc_text_lower
        if isinstance(node, NotNode):
            return not cls.evaluate(node.child, doc_text_lower=doc_text_lower, doc_tokens=doc_tokens)
        if isinstance(node, AndNode):
            return cls.evaluate(node.left, doc_text_lower=doc_text_lower, doc_tokens=doc_tokens) and cls.evaluate(
                node.right, doc_text_lower=doc_text_lower, doc_tokens=doc_tokens
            )
        if isinstance(node, OrNode):
            return cls.evaluate(node.left, doc_text_lower=doc_text_lower, doc_tokens=doc_tokens) or cls.evaluate(
                node.right, doc_text_lower=doc_text_lower, doc_tokens=doc_tokens
            )
        return True
