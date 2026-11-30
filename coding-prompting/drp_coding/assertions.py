"""Parsing the agent's block of assertions into a set.

A report is a block of Python whose top-level statements are all `assert`
statements. Each assertion is canonicalized with `ast.unparse`, so whitespace and
formatting do not change the set, and checked against a small denylist (no
introspection of the solution, no I/O, no imports). A set is a tuple of unique
canonical assertion strings, in the order the agent wrote them.
"""

import ast
from typing import FrozenSet, Optional, Tuple

MAX_ASSERTS = 24  # a larger set is rejected (the prompts say so)
MAX_ASSERT_CHARS = 2000  # a longer assertion is rejected

# Modules pre-imported into the namespace the assertions run in (an assertion cannot import).
PRELUDE_MODULES: Tuple[str, ...] = (
    "math", "re", "itertools", "collections", "functools", "string", "heapq",
    "bisect", "operator", "fractions", "decimal", "statistics", "copy", "json",
    "typing",
)

# Names an assertion may not reference: introspection of the solution (which the judge
# never sees), I/O, dynamic execution, and process control.
FORBIDDEN_NAMES: FrozenSet[str] = frozenset({
    "inspect", "open", "eval", "exec", "compile", "__import__", "globals",
    "locals", "vars", "getattr", "setattr", "delattr", "input", "breakpoint",
    "exit", "quit", "help", "dir", "memoryview", "os", "sys", "subprocess",
    "importlib", "socket", "shutil", "pathlib", "ctypes", "signal",
    "threading", "multiprocessing", "builtins", "__builtins__", "dis",
    "traceback", "gc", "code", "codeop", "pickle", "marshal", "types",
})

# Top-level statements dropped from a block instead of making it malformed: imports and
# function or class definitions (a harness around the assertions).
_DROPPED_NODES = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _is_docstring(node: ast.AST) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _check_node(node: ast.AST) -> Optional[str]:
    """A reason string if the assertion uses something forbidden, else None."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in FORBIDDEN_NAMES:
            return f"forbidden name '{sub.id}'"
        if isinstance(sub, ast.Attribute) and sub.attr.startswith("__"):
            return f"forbidden dunder attribute '{sub.attr}'"
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            return "imports are not allowed"
        if isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await)):
            return "yield/await are not allowed"
        if isinstance(sub, (ast.Global, ast.Nonlocal)):
            return "global/nonlocal are not allowed"
    return None


def parse_assertions(source: str, max_asserts: int = MAX_ASSERTS,
                     max_assert_chars: int = MAX_ASSERT_CHARS) -> Tuple[Optional[Tuple[str, ...]], Optional[str]]:
    """(the canonical assertions, None), or (None, why the block is malformed).

    Lenient about the wrapper, strict about the content: a syntax error on the last
    line (an answer cut off mid-statement) drops that line, up to three times;
    top-level imports, function and class definitions, and docstrings are dropped;
    every other top-level statement must be an `assert`. Comments are dropped by the
    canonicalization. An empty block is the empty set, but a block holding only
    comments, or with nothing left after the dropping, is malformed."""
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
                return None, f"syntax error: {e.msg} (line {e.lineno})"
            del lines[e.lineno - 1:]
            dropped_lines += 1
    items = []
    dropped_nodes = 0
    for node in tree.body:
        if isinstance(node, _DROPPED_NODES) or _is_docstring(node):
            dropped_nodes += 1
            continue
        if not isinstance(node, ast.Assert):
            return None, f"top-level statement is not an assert: {type(node).__name__}"
        reason = _check_node(node)
        if reason:
            return None, reason
        canon = ast.unparse(node)
        if len(canon) > max_assert_chars:
            return None, f"assertion longer than {max_assert_chars} characters"
        if canon not in items:
            items.append(canon)
    if len(items) > max_asserts:
        return None, f"more than {max_asserts} assertions"
    if not tree.body and any(ln.strip() for ln in lines):
        return None, "block holds only comments"
    if not items and (dropped_lines or dropped_nodes):
        return None, (f"no assert statement left after dropping {dropped_nodes} non-assert statement(s) "
                      f"and {dropped_lines} incomplete line(s)")
    return tuple(items), None
