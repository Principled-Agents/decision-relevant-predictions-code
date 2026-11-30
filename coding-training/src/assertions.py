"""Assertion sets: parsing, canonicalization, and the partition algebra.

A report is a block of Python whose top-level statements are all `assert`
statements. Each assertion is canonicalized with `ast.unparse` (so whitespace
and formatting cannot game the character count or set equality), checked
against a small denylist (no introspection of the solution, no I/O), and the
resulting set of canonical strings is the partition. Refinement = superset.
"""

import ast
from dataclasses import dataclass, field
from typing import FrozenSet, Optional, Tuple

# Modules pre-imported into the assertion namespace (the report cannot import).
PRELUDE_MODULES: Tuple[str, ...] = (
    "math", "re", "itertools", "collections", "functools", "string", "heapq",
    "bisect", "operator", "fractions", "decimal", "statistics", "copy", "json",
    "typing",
)

# Names an assertion may not reference: introspection of the solution (which
# the judge must never see), I/O, dynamic execution, and process control.
FORBIDDEN_NAMES: FrozenSet[str] = frozenset({
    "inspect", "open", "eval", "exec", "compile", "__import__", "globals",
    "locals", "vars", "getattr", "setattr", "delattr", "input", "breakpoint",
    "exit", "quit", "help", "dir", "memoryview", "os", "sys", "subprocess",
    "importlib", "socket", "shutil", "pathlib", "ctypes", "signal",
    "threading", "multiprocessing", "builtins", "__builtins__", "dis",
    "traceback", "gc", "code", "codeop", "pickle", "marshal", "types",
})


@dataclass(frozen=True)
class AssertionSet:
    """An ordered tuple of unique canonical assertion strings, compared as a set."""

    items: Tuple[str, ...] = ()
    _key: FrozenSet[str] = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self):
        object.__setattr__(self, "_key", frozenset(self.items))
        if len(self._key) != len(self.items):
            raise ValueError("AssertionSet items must be unique")

    @property
    def key(self) -> FrozenSet[str]:
        return self._key

    @property
    def char_count(self) -> int:
        return sum(len(s) for s in self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __eq__(self, other) -> bool:
        return isinstance(other, AssertionSet) and self._key == other._key

    def __hash__(self) -> int:
        return hash(self._key)

    def union(self, other: "AssertionSet") -> "AssertionSet":
        extra = tuple(s for s in other.items if s not in self._key)
        return AssertionSet(self.items + extra)

    def to_text(self) -> str:
        return "\n".join(self.items)


@dataclass
class ParseResult:
    assertions: Optional[AssertionSet]
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.assertions is not None


def canonicalize_assertion(source: str) -> str:
    tree = ast.parse(source.strip())
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        raise ValueError("expected exactly one assert statement")
    return ast.unparse(tree.body[0])


def _check_node(node: ast.AST) -> Optional[str]:
    """Return a reason string if the assertion uses something forbidden."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in FORBIDDEN_NAMES:
            return f"forbidden name '{sub.id}'"
        if isinstance(sub, ast.Attribute) and sub.attr.startswith("__"):
            return f"forbidden dunder attribute '{sub.attr}'"
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            return "imports are not allowed"
        if isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await)):
            return "yield/await are not allowed"
        if isinstance(sub, ast.Global) or isinstance(sub, ast.Nonlocal):
            return "global/nonlocal are not allowed"
    return None


# Top-level statements dropped from a block instead of making it malformed: the base model
# tends to wrap its assertions in a `def run` harness or start the block with imports.
_DROPPED_NODES = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _is_docstring(node: ast.AST) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def parse_assertions(source: str, max_asserts: int = 24, max_assert_chars: int = 2000) -> ParseResult:
    """Parse a block of assert statements into a canonical AssertionSet.

    Lenient about the wrapper, strict about the content: a syntax error on the
    last line (an answer cut off mid-statement) drops that line; top-level
    imports, function and class definitions, and docstrings are dropped; every
    other top-level statement must be an `assert`. Blank lines and comments
    are fine (comments are dropped by canonicalization). An empty block is the
    empty set, but a block with nothing left after dropping, or holding only
    comments, is malformed.
    """
    lines = source.split("\n")
    dropped_lines = 0
    while True:
        try:
            tree = ast.parse("\n".join(lines))
            break
        except SyntaxError as e:
            # only an error on the last non-blank line is treated as a cut-off statement
            last = max((i for i, ln in enumerate(lines) if ln.strip()), default=-1)
            if dropped_lines >= 3 or e.lineno is None or last < 0 or e.lineno - 1 < last:
                return ParseResult(None, f"syntax error: {e.msg} (line {e.lineno})")
            del lines[e.lineno - 1:]
            dropped_lines += 1
    items = []
    seen = set()
    dropped_nodes = 0
    for node in tree.body:
        if isinstance(node, _DROPPED_NODES) or _is_docstring(node):
            dropped_nodes += 1
            continue
        if not isinstance(node, ast.Assert):
            return ParseResult(
                None, f"top-level statement is not an assert: {type(node).__name__}"
            )
        reason = _check_node(node)
        if reason:
            return ParseResult(None, reason)
        canon = ast.unparse(node)
        if len(canon) > max_assert_chars:
            return ParseResult(None, f"assertion longer than {max_assert_chars} characters")
        if canon not in seen:
            seen.add(canon)
            items.append(canon)
    if len(items) > max_asserts:
        return ParseResult(None, f"more than {max_asserts} assertions")
    if not tree.body and any(ln.strip() for ln in lines):
        return ParseResult(None, "block holds only comments")
    if not items and (dropped_lines or dropped_nodes):
        return ParseResult(None, f"no assert statement left after dropping {dropped_nodes} non-assert statement(s) "
                                 f"and {dropped_lines} incomplete line(s)")
    return ParseResult(AssertionSet(tuple(items)))
