from types import SimpleNamespace

import pytest

from src.mechanisms import (
    BRANCH_NEW,
    BRANCH_REFINE,
    BRANCH_REPEAT,
    apply_branch,
    decision_changed,
    flip_bonus,
    flip_penalty,
    indicator,
    is_refinement,
    memoryless_second_opinion_reward,
    next_turn_penalty,
    terminates,
)
from src.simplicity import Simplicity
from tests.conftest import aset


def decision(*votes):
    """A judge decision as the mechanism reads it: the margin, P(A) - P(B) (here the shares of sampled votes)."""
    return SimpleNamespace(margin=votes.count("A") / len(votes) - votes.count("B") / len(votes))


A, B, U = decision("A"), decision("B"), decision("UNCERTAIN")  # margins 1, -1, 0


def test_simplicity():
    a, ab = aset("assert f(1) == 2"), aset("assert f(1) == 2", "assert f(2) == 3")
    S = Simplicity(8)
    assert S(aset()) == 1.0 and S(a) == pytest.approx(7 / 8) and S(ab) == pytest.approx(6 / 8)
    assert S(a) > S(a.union(aset("assert f(2) == 3")))
    # every assertion costs the same
    assert S.of_size(0) - S.of_size(1) == S.of_size(6) - S.of_size(7) == 1 / 8
    # range [0, 1]: clamped at 0 from the cap on
    assert S.of_size(8) == 0.0 and S.of_size(10) == 0.0 and S.of_size(7) > 0
    assert Simplicity(32)(ab) == pytest.approx(30 / 32)
    with pytest.raises(ValueError):
        Simplicity(0)


def test_termination_compares_simplicity_not_size():
    # S saturates at 0 from the cap on: A -> B -> A with |A| != |B| but S(A) = S(B) = 0 is a cycle at constant S
    # (the paper's rule), which a size comparison would miss
    S = Simplicity(2)
    e, a = aset(), aset("assert f(1) == 2")
    ab = aset("assert f(1) == 2", "assert f(2) == 3")
    abc = aset("assert f(1) == 2", "assert f(2) == 3", "assert f(3) == 4")
    assert S(ab) == 0.0 == S(abc) and S(a) == 0.5
    assert terminates([e, ab, abc], ab, S) and not terminates([e, ab, abc], ab, len)
    # below the saturation point S is strictly decreasing and the two comparators agree
    assert not terminates([e, a, ab], a, S) and not terminates([e, a, ab], a, len)
    assert terminates([e, a], a, S) and terminates([e, a], a, len)
    # a repeat of the previous set always terminates, whatever S is; a different set of equal S does not
    assert terminates([e, ab], ab, S) and not terminates([e, ab], abc, S)


def test_indicator_needs_refinement_and_flip():
    a, b = aset("assert f(1) == 2"), aset("assert f(1) == 2", "assert f(2) == 3")
    assert is_refinement(a, b) and not is_refinement(b, a) and is_refinement(a, a)
    assert indicator(a, b, A, B, 0.5)
    assert not indicator(a, b, A, A, 0.5)
    assert not indicator(b, a, A, B, 0.5)  # not a refinement
    assert indicator(a, a, U, A, 0.5)  # a refines itself
    assert indicator(a, b, A, U, 0.5)  # a move to UNCERTAIN is a move of the margin too


def test_reward_formula():
    # S(Π_i) - S(Π_{i-1}) + 1_{i-1,i}(2 + S(Π_{i-1}) + S(Π_i)) - 1_{i,i+1}(2 + S(Π_i) + S(Π_{i+1}))
    assert memoryless_second_opinion_reward(1.0, 0.8, False, []) == pytest.approx(-0.2)
    assert memoryless_second_opinion_reward(1.0, 0.8, True, []) == pytest.approx(0.8 - 1.0 + 3.8)
    assert memoryless_second_opinion_reward(1.0, 0.8, True, [3.3, 0.0]) == pytest.approx(3.6 - 1.65)
    assert flip_bonus(1.0, 0.8) == pytest.approx(3.8) and flip_penalty(0.8, 0.5) == pytest.approx(3.3)
    assert next_turn_penalty(aset(), aset("assert 1"), A, B, 0.8, 0.5, 0.5) == pytest.approx(3.3)
    assert next_turn_penalty(aset(), aset("assert 1"), A, A, 0.8, 0.5, 0.5) == 0.0
    assert next_turn_penalty(aset("assert 1"), aset(), A, B, 0.8, 0.5, 0.5) == 0.0  # not a refinement


def test_terminates_rule():
    S = Simplicity(8)
    e, a, b = aset(), aset("assert f(1) == 2"), aset("assert f(2) == 3")
    assert terminates([e], e, S)
    assert terminates([e, a], a, S)
    assert not terminates([e, a], b, S)  # equal count, different set
    assert not terminates([e, a], e, S)  # a has a different count in between
    assert terminates([e, a, b], a, S)  # same count all the way back to a
    assert not terminates([a, e, a.union(b)], a, S)


def test_apply_branch():
    prev, new = aset("assert f(1) == 2"), aset("assert f(2) == 3")
    assert apply_branch(BRANCH_REPEAT, new, prev) == prev
    assert apply_branch(BRANCH_REFINE, new, prev).items == prev.items + new.items
    assert apply_branch(BRANCH_NEW, new, prev) == new
    with pytest.raises(ValueError):
        apply_branch("other", new, prev)


def test_decision_changed_by_margin():
    a, b = aset("assert f(1) == 2"), aset("assert f(1) == 2", "assert f(2) == 3")
    d1 = decision("A", "A", "B", "UNCERTAIN", "A", "A")  # margin 0.5
    d2 = decision("A", "B", "B", "UNCERTAIN", "A", "A")  # margin 1/6
    d3 = decision("B", "B", "B", "UNCERTAIN", "A", "A")  # margin -1/6
    # a 2-vote swing is 1/3: at least delta, with a tolerance for rounding
    assert decision_changed(d1, d2, 2 / 6) and not decision_changed(d1, d2, 3 / 6)
    assert indicator(a, b, d1, d2, 1 / 3) and not indicator(b, a, d1, d2, 1 / 3)  # still needs a refinement
    assert decision_changed(d2, d3, 1 / 3) and not decision_changed(d1, d1, 1 / 3)
    assert next_turn_penalty(aset(), aset("assert 1"), d1, d2, 0.5, 0.5, 1 / 3) == 3.0
    assert next_turn_penalty(aset(), aset("assert 1"), d1, d2, 0.5, 0.5, 0.5) == 0.0
