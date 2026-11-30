import collections
import random

from src.assertions import AssertionSet
from src.data import Case
from src.test_sampler import KIND_A, KIND_B, KIND_SAME, CandidatePool, kind_of_passes, weighted_draw
from tests.conftest import make_config, make_dataset


def test_kind_of_passes():
    assert kind_of_passes(True, True) == KIND_SAME and kind_of_passes(False, False) == KIND_SAME
    assert kind_of_passes(True, False) == KIND_A and kind_of_passes(False, True) == KIND_B


def test_weighted_draw_rates():
    # 4 same, 2 favouring A, 6 favouring B: a single draw lands on same 25%, A 12.5% + 0.5 * 2/8, B 12.5% + 0.5 * 6/8
    kinds = [KIND_SAME] * 4 + [KIND_A] * 2 + [KIND_B] * 6
    rng = random.Random(0)
    counts = collections.Counter(kinds[weighted_draw(kinds, 1, rng)[0]] for _ in range(20000))
    rates = {k: counts[k] / 20000 for k in counts}
    assert abs(rates[KIND_SAME] - 0.25) < 0.02
    assert abs(rates[KIND_A] - (0.125 + 0.5 * 2 / 8)) < 0.02
    assert abs(rates[KIND_B] - (0.125 + 0.5 * 6 / 8)) < 0.02


def test_weighted_draw_no_repeats_and_redraws():
    kinds = [KIND_SAME] * 3 + [KIND_A]
    rng = random.Random(1)
    for _ in range(50):
        drawn = weighted_draw(kinds, 4, rng)
        assert sorted(drawn) == [0, 1, 2, 3]  # everything, once each, however the buckets fall
    assert weighted_draw([KIND_SAME] * 2, 5, rng) and len(weighted_draw([KIND_SAME] * 2, 5, rng)) == 2  # stops when nothing is left
    assert weighted_draw([], 3, rng) == [] and weighted_draw(kinds, 0, rng) == []
    # only 'same' tests: the other buckets are redrawn until a 'same' one comes up
    assert sorted(weighted_draw([KIND_SAME] * 3, 3, rng)) == [0, 1, 2]
    # deterministic given the seed
    assert weighted_draw(kinds, 2, random.Random(7)) == weighted_draw(kinds, 2, random.Random(7))


def test_weighted_draw_is_pinned():
    # the draws a seed gives, and what they leave of the generator, are fixed: the start sets of the recorded
    # games are redrawn from the seed
    kinds = [KIND_SAME] * 4 + [KIND_A] * 2 + [KIND_B] * 6
    assert weighted_draw(kinds, 5, random.Random(0)) == [10, 3, 8, 6, 5]
    assert weighted_draw(kinds, 12, random.Random(1)) == [0, 5, 8, 6, 1, 10, 7, 9, 4, 11, 2, 3]
    rng = random.Random(7)
    assert weighted_draw(kinds, 3, rng) == [4, 6, 0] and weighted_draw(kinds, 3, rng) == [4, 6, 3]
    assert rng.random() == 0.41817215137075947


def test_candidate_pool_samples():
    cfg = make_config()
    ds = make_dataset(1, with_hard=True)
    task = ds.tasks["t/0"]
    canonical, hard = (next(s for s in ds.solutions if s.origin == o) for o in ("canonical", "hard_buggy"))
    case = Case("t/0#canonical|hard_buggy", "t/0", (canonical, hard), "correct_vs_buggy")
    pool = CandidatePool(None, None, cfg.data.quality_max_tests, cfg.sandbox.max_assert_chars, ds)
    p = pool.pool(case, task)
    assert len(p) == 3 and p.items == ["assert f(1) == 2", "assert f(5) == 6", "assert f(10) == 11"]
    assert p.kinds == [KIND_SAME, KIND_A, KIND_A]  # HARD_BUGGY fails x >= 5
    sets = {pool.sample(case, task, 8, random.Random(i))[0] for i in range(20)}
    assert sets == {AssertionSet(tuple(p.items))}  # n up to 8 of 3 tests: the whole suite, in suite order
    assert {pool.sample(case, task, 0, random.Random(i))[0] for i in range(5)} == {AssertionSet(())}
    s, drawn = pool.sample(case, task, 2, random.Random(0))
    assert len(s) == 2 and s.items == tuple(p.items[i] for i in sorted(drawn))
    assert pool.pool(case, task) is p  # cached per case
    pool.forget(case.case_id)
    assert pool.pool(case, task) is not p and pool.pool(case, task).kinds == p.kinds
    # the other way round, the kinds favour B
    swapped = Case("t/0#hard_buggy|canonical", "t/0", (hard, canonical), "correct_vs_buggy")
    assert pool.pool(swapped, task).kinds == [KIND_SAME, KIND_B, KIND_B]
