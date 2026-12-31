"""Safe metadata filter DSL parser, AST nodes, and predicate compiler."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable, Mapping, Sequence

FilterPredicate = Callable[[Mapping[str, Any]], bool]


class FilterSyntaxError(ValueError):
    """Raised when a metadata filter expression cannot be parsed."""


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str
    value: str
    pos: int


_TOKEN_SPEC: tuple[tuple[str, str], ...] = (
    ("WS", r"\s+"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("LBRACKET", r"\["),
    ("RBRACKET", r"\]"),
    ("COMMA", r","),
    ("OP", r"!=|<=|>=|=|<|>"),
    ("STRING", r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\""),
    ("NUMBER", r"-?\d+(?:\.\d+)?"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_.-]*"),
)

_TOKEN_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in _TOKEN_SPEC))
_KEYWORDS = {"AND", "OR", "NOT", "IN", "CONTAINS", "TRUE", "FALSE", "NULL"}


def tokenize_filter(expression: str) -> list[_Token]:
    """Lex a filter expression string into typed tokens."""
    tokens: list[_Token] = []
    pos = 0
    length = len(expression)
    while pos < length:
        match = _TOKEN_RE.match(expression, pos)
        if match is None:
            raise FilterSyntaxError(
                f"Unexpected character {expression[pos]!r} at position {pos}"
            )
        kind = match.lastgroup or ""
        text = match.group()
        if kind != "WS":
            if kind == "IDENT" and text.upper() in _KEYWORDS:
                tokens.append(_Token(text.upper(), text, pos))
            else:
                tokens.append(_Token(kind, text, pos))
        pos = match.end()
    return tokens


@dataclass(frozen=True, slots=True)
class FilterNode:
    """Base marker class for metadata filter AST nodes."""


@dataclass(frozen=True, slots=True)
class ComparisonNode(FilterNode):
    """Leaf predicate comparing a metadata field to a literal value."""

    field: str
    operator: str
    value: Any


@dataclass(frozen=True, slots=True)
class LogicalNode(FilterNode):
    """Boolean `AND` / `OR` node combining child expressions."""

    operator: str
    left: FilterNode
    right: FilterNode


@dataclass(frozen=True, slots=True)
class NotNode(FilterNode):
    """Boolean negation node."""

    operand: FilterNode


class _Parser:
    def __init__(self, tokens: Sequence[_Token]) -> None:
        self._tokens = list(tokens)
        self._index = 0

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _consume(self, expected: str | None = None) -> _Token:
        tok = self._peek()
        if tok is None:
            raise FilterSyntaxError(
                f"Unexpected end of expression (expected {expected or 'token'})"
            )
        if expected is not None and tok.kind != expected:
            raise FilterSyntaxError(
                f"Expected {expected}, got {tok.kind} ({tok.value!r}) at position {tok.pos}"
            )
        self._index += 1
        return tok

    def parse(self) -> FilterNode:
        if not self._tokens:
            raise FilterSyntaxError("Filter expression cannot be empty")
        node = self._parse_or()
        if self._peek() is not None:
            extra = self._peek()
            assert extra is not None
            raise FilterSyntaxError(
                f"Unexpected trailing token {extra.value!r} at position {extra.pos}"
            )
        return node

    def _parse_or(self) -> FilterNode:
        node = self._parse_and()
        while (tok := self._peek()) is not None and tok.kind == "OR":
            self._consume("OR")
            node = LogicalNode("OR", node, self._parse_and())
        return node

    def _parse_and(self) -> FilterNode:
        node = self._parse_not()
        while (tok := self._peek()) is not None and tok.kind == "AND":
            self._consume("AND")
            node = LogicalNode("AND", node, self._parse_not())
        return node

    def _parse_not(self) -> FilterNode:
        if (tok := self._peek()) is not None and tok.kind == "NOT":
            self._consume("NOT")
            return NotNode(self._parse_not())
        return self._parse_primary()

    def _parse_primary(self) -> FilterNode:
        tok = self._peek()
        if tok is None:
            raise FilterSyntaxError("Unexpected end of expression")
        if tok.kind == "LPAREN":
            self._consume("LPAREN")
            inner = self._parse_or()
            self._consume("RPAREN")
            return inner
        return self._parse_comparison()

    def _parse_comparison(self) -> ComparisonNode:
        field_tok = self._consume("IDENT")
        op_tok = self._peek()
        if op_tok is None:
            raise FilterSyntaxError(f"Expected operator after field {field_tok.value!r}")
        if op_tok.kind == "OP":
            self._consume("OP")
            value = self._parse_literal()
            return ComparisonNode(field_tok.value, op_tok.value, value)
        if op_tok.kind == "IN":
            self._consume("IN")
            values = self._parse_list()
            return ComparisonNode(field_tok.value, "IN", tuple(values))
        if op_tok.kind == "CONTAINS":
            self._consume("CONTAINS")
            value = self._parse_literal()
            return ComparisonNode(field_tok.value, "CONTAINS", value)
        raise FilterSyntaxError(
            f"Unsupported operator {op_tok.value!r} at position {op_tok.pos}"
        )

    def _parse_list(self) -> list[Any]:
        self._consume("LBRACKET")
        items: list[Any] = []
        if (tok := self._peek()) is not None and tok.kind == "RBRACKET":
            self._consume("RBRACKET")
            return items
        items.append(self._parse_literal())
        while (tok := self._peek()) is not None and tok.kind == "COMMA":
            self._consume("COMMA")
            items.append(self._parse_literal())
        self._consume("RBRACKET")
        return items

    def _parse_literal(self) -> Any:
        tok = self._consume()
        if tok.kind == "STRING":
            raw = tok.value[1:-1]
            return raw.replace(r"\'", "'").replace(r'\"', '"').replace(r"\\", "\\")
        if tok.kind == "NUMBER":
            return float(tok.value) if "." in tok.value else int(tok.value)
        if tok.kind == "TRUE":
            return True
        if tok.kind == "FALSE":
            return False
        if tok.kind == "NULL":
            return None
        if tok.kind == "IDENT":
            return tok.value
        raise FilterSyntaxError(
            f"Expected literal value, got {tok.value!r} at position {tok.pos}"
        )


def parse_filter(expression: str) -> FilterNode:
    """Parse a filter DSL string into an AST node."""
    tokens = tokenize_filter(expression)
    return _Parser(tokens).parse()


def _resolve_field(data: Mapping[str, Any], path: str) -> Any:
    current: Any = data
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            return None
    return current


def _eval_comparison(actual: Any, operator: str, expected: Any) -> bool:
    if operator == "=":
        return actual == expected
    if operator == "!=":
        return actual != expected
    if operator == "IN":
        if isinstance(actual, (list, tuple, set, frozenset)):
            return any(item in expected for item in actual)
        return actual in expected
    if operator == "CONTAINS":
        if actual is None:
            return False
        if isinstance(actual, str) and isinstance(expected, str):
            return expected.lower() in actual.lower()
        if isinstance(actual, (list, tuple, set, frozenset)):
            return expected in actual
        return False
    if actual is None or expected is None:
        return False
    try:
        if operator == "<":
            return bool(actual < expected)
        if operator == "<=":
            return bool(actual <= expected)
        if operator == ">":
            return bool(actual > expected)
        if operator == ">=":
            return bool(actual >= expected)
    except TypeError:
        return False
    raise FilterSyntaxError(f"Unknown operator {operator!r}")


def compile_ast(node: FilterNode) -> FilterPredicate:
    """Compile a parsed `FilterNode` AST into a reusable predicate function."""
    if isinstance(node, ComparisonNode):
        field = node.field
        op = node.operator
        value = node.value
        return lambda doc: _eval_comparison(_resolve_field(doc, field), op, value)
    if isinstance(node, NotNode):
        inner = compile_ast(node.operand)
        return lambda doc: not inner(doc)
    if isinstance(node, LogicalNode):
        left = compile_ast(node.left)
        right = compile_ast(node.right)
        if node.operator == "AND":
            return lambda doc: left(doc) and right(doc)
        return lambda doc: left(doc) or right(doc)
    raise TypeError(f"Unsupported AST node type: {type(node).__name__}")


def compile_filter(expression: str) -> FilterPredicate:
    """Parse and compile a filter expression into a callable predicate."""
    return compile_ast(parse_filter(expression))
