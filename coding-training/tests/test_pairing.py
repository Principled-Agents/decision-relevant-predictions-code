import random

import pytest

from src.data import Dataset, Solution, disjoint_pairs
from src.evalplus import filter_hidden_module, hidden_tests_module
from tests.conftest import make_task


def _sols(n_correct, n_buggy):
    return ([Solution(f"t/1#c{i}", "t/1", f"def f(x):\n    return x + {i}\n", True, "correct") for i in range(n_correct)]
            + [Solution(f"t/1#b{i}", "t/1", f"def f(x):\n    return x - {i}\n", False, "incorrect") for i in range(n_buggy)])


def _types(pairs):
    return sorted(("bb", "cb")[a.is_correct + b.is_correct] for a, b in pairs)


@pytest.mark.parametrize("n_correct, n_buggy, per_type, expected", [
    (8, 24, 8, ["bb"] * 8 + ["cb"] * 8),  # the full complement: 8 + 8 uses 8 correct and 24 buggy
    (8, 23, 8, ["bb"] * 7 + ["cb"] * 7),  # a pair of pairs costs three buggy solutions
    (3, 24, 8, ["bb"] * 3 + ["cb"] * 3),  # capped by the correct count
    (8, 24, 2, ["bb"] * 2 + ["cb"] * 2),  # capped by pairs_per_type
    (1, 2, 8, ["cb"]),  # short of a pair of pairs: one correct-vs-buggy, no buggy-vs-buggy
    (0, 24, 8, ["bb"] * 8),  # no correct solution: buggy-vs-buggy only
    (0, 5, 8, ["bb"] * 2),
    (8, 0, 8, []),  # no buggy solution: no pair
    (0, 1, 8, []),
])
def test_disjoint_pairs_counts(n_correct, n_buggy, per_type, expected):
    pairs = disjoint_pairs(_sols(n_correct, n_buggy), per_type, random.Random(0))
    assert _types(pairs) == expected
    used = [s.solution_id for a, b in pairs for s in (a, b)]
    assert len(used) == len(set(used))  # every solution in at most one pair


def test_disjoint_pairs_seeded_and_covering():
    sols = _sols(8, 24)
    a = disjoint_pairs(sols, 8, random.Random("seed"))
    b = disjoint_pairs(sols, 8, random.Random("seed"))
    assert [(x.solution_id, y.solution_id) for x, y in a] == [(x.solution_id, y.solution_id) for x, y in b]
    assert disjoint_pairs(sols, 8, random.Random("other")) != a
    assert {s.solution_id for x, y in a for s in (x, y)} == {s.solution_id for s in sols}


def test_cases_for_disjoint():
    task = make_task("t/1")
    ds = Dataset({"t/1": task}, _sols(8, 24), ["t/1"], [])
    cases = ds.cases_for("train", seed=0)
    assert sorted(c.pair_type for c in cases) == ["buggy_vs_buggy"] * 8 + ["correct_vs_buggy"] * 8
    ids = [s.solution_id for c in cases for s in c.solutions]
    assert len(ids) == len(set(ids)) == 32
    assert all(c.case_id.startswith("t/1#") and "|" in c.case_id for c in cases)
    assert all(c.pair_type == ("buggy_vs_buggy", "correct_vs_buggy")[sum(s.is_correct for s in c.solutions)] for c in cases)


def test_cases_for_is_pinned():
    # the pairs, their order and their A/B order depend on the seed and the solution ids alone: the same cases, with
    # the same ids, on every machine (a recorded game names its pair by the case id)
    ds = Dataset({"t/1": make_task("t/1")}, _sols(8, 24), ["t/1"], [])
    assert [c.case_id for c in ds.cases_for("train", seed=0)] == [
        "t/1#c4|b6", "t/1#b12|c3", "t/1#c2|b20", "t/1#c1|b23", "t/1#c7|b11", "t/1#b9|c5", "t/1#c6|b7", "t/1#b2|c0",
        "t/1#b19|b18", "t/1#b4|b8", "t/1#b22|b13", "t/1#b21|b14", "t/1#b10|b3", "t/1#b16|b1", "t/1#b0|b15", "t/1#b5|b17"]
    assert [c.case_id for c in ds.cases_for("train", seed=3)][:3] == ["t/1#c0|b20", "t/1#b6|c6", "t/1#c4|b1"]
    assert [(c.case_id, c.pair_type) for c in ds.cases_for("train", seed=0, pairs_per_type=2)] == [
        ("t/1#c4|b6", "correct_vs_buggy"), ("t/1#b12|c3", "correct_vs_buggy"),
        ("t/1#b23|b20", "buggy_vs_buggy"), ("t/1#b9|b11", "buggy_vs_buggy")]
    # the order of the solutions in the dataset does not matter
    shuffled = _sols(8, 24)
    random.Random(1).shuffle(shuffled)
    again = Dataset({"t/1": make_task("t/1")}, shuffled, ["t/1"], []).cases_for("train", seed=0)
    assert [c.case_id for c in again] == [c.case_id for c in ds.cases_for("train", seed=0)]


def test_filter_hidden_module():
    module = hidden_tests_module([[1], [2], [3], [4]], [2, 3, 4, 5])
    new, n_out = filter_hidden_module(module, [3, 1, 9])
    ns = {}
    exec(new, ns)
    assert ns["inputs"] == [[2], [4]] and ns["results"] == [3, 5]
    assert n_out == 2
