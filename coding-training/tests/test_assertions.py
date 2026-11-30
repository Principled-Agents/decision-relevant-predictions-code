import pytest

from src.assertions import AssertionSet, canonicalize_assertion, parse_assertions
from tests.conftest import aset


def test_canonicalization_ignores_whitespace_and_comments():
    r = parse_assertions("assert  f( 1 )==2  # comment\n\nassert f(2) == 3\n")
    assert r.ok
    assert r.assertions.items == ("assert f(1) == 2", "assert f(2) == 3")
    assert r.assertions.char_count == len("assert f(1) == 2") + len("assert f(2) == 3")


def test_empty_block_is_empty_set():
    r = parse_assertions("\n  \n")
    assert r.ok and len(r.assertions) == 0 and r.assertions.char_count == 0


def test_duplicates_collapse():
    r = parse_assertions("assert f(1) == 2\nassert f(1)==2")
    assert r.ok and len(r.assertions) == 1


@pytest.mark.parametrize(
    "src",
    [
        "x = 1\nassert x",
        "import os",  # nothing left after dropping the import
        "# just a comment\n# and another",  # reasoning written as comments
        "def f():\n    pass",
        "assert inspect.getsource(f)",
        "assert f.__code__",
        "assert open('x')",
        "assert __import__('os')",
        "assert getattr(f, 'x')",
        "print(1)",
        "assert (yield)",
    ],
)
def test_forbidden(src):
    assert not parse_assertions(src).ok


def test_dropped_statements():
    # imports, definitions, and docstrings are dropped when an assert remains
    r = parse_assertions('"""tests"""\nimport os\nfrom sys import argv\n\ndef helper(x):\n    return x\n\nclass C:\n    pass\n\nassert f(1) == 2\n')
    assert r.ok and r.assertions.items == ("assert f(1) == 2",)
    # a statement cut off on the last line is dropped; earlier syntax errors are not
    r = parse_assertions("assert f(1) == 2\nassert f(2) ==")
    assert r.ok and r.assertions.items == ("assert f(1) == 2",)
    assert not parse_assertions("assert f(2) ==\nassert f(1) == 2").ok


def test_limits():
    assert not parse_assertions("\n".join(f"assert f({i})" for i in range(5)), max_asserts=4).ok
    assert not parse_assertions("assert f('" + "a" * 50 + "')", max_assert_chars=40).ok
    assert not parse_assertions("assert f(1").ok


def test_set_algebra():
    a = aset("assert f(1) == 2")
    b = aset("assert f(2) == 3", "assert f(1)==2")
    assert a.key <= b.key
    assert a != b and a == aset("assert f(1)==2")
    u = a.union(b)
    assert u.items == ("assert f(1) == 2", "assert f(2) == 3")
    assert hash(a) == hash(aset("assert f(1) == 2"))
    with pytest.raises(ValueError):
        AssertionSet(("assert 1", "assert 1"))


def test_canonicalize_rejects_non_assert():
    with pytest.raises(ValueError):
        canonicalize_assertion("x = 1")
