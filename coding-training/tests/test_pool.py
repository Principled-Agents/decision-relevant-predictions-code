import random

import pytest

from src.pool import CaseSampler, GamePool, state_better_index, state_pass_frac
from src.test_sampler import CandidatePool
from tests.conftest import aset, make_config, make_dataset

TESTS = aset("assert f(1) == 2", "assert f(5) == 6", "assert f(10) == 11")  # the tiny tasks' hidden tests


def make_pool(ds, cfg, **kwargs):
    """A pool whose start sets are drawn from the dataset's recorded per-test results (no sandbox run)."""
    candidates = CandidatePool(None, None, cfg.data.quality_max_tests, cfg.sandbox.max_assert_chars, ds)
    return GamePool(ds, "train", cfg, candidate_pool=candidates, **kwargs)


def test_sampler_pairs_take_turns_across_pair_types():
    ds = make_dataset(4, with_hard=True, with_edge=True)  # one pair of each type per task
    cases = ds.cases_for("train")
    assert len(cases) == 8 and sum(c.pair_type == "buggy_vs_buggy" for c in cases) == 4
    s = CaseSampler(cases, rng=random.Random(0))
    drawn = [s.draw() for _ in range(12)]
    assert [c.pair_type for c in drawn] == ["buggy_vs_buggy", "correct_vs_buggy"] * 6
    # each type cycles through all its pairs before repeating one
    bvb = [c.case_id for c in drawn if c.pair_type == "buggy_vs_buggy"]
    cvb = [c.case_id for c in drawn if c.pair_type == "correct_vs_buggy"]
    assert len(set(bvb[:4])) == 4 and len(set(cvb[:4])) == 4 and set(bvb[4:]) <= set(bvb[:4])
    # a single pair type: plain cycling
    only = make_dataset(4).cases_for("train")
    assert {c.pair_type for c in only} == {"correct_vs_buggy"}
    s = CaseSampler(only, rng=random.Random(0))
    assert sorted(s.draw().case_id for _ in range(4)) == sorted(c.case_id for c in only)
    with pytest.raises(ValueError):
        CaseSampler([], rng=random.Random(0))


def test_pool_start_and_advance():
    ds = make_dataset(2)
    cfg = make_config()
    cfg.mechanism.max_turns = 3
    cfg.pool.games_per_step = 3
    pool = make_pool(ds, cfg, seed=0)
    states = pool.states()
    assert len(states) == 3 and all(s.turn == 1 and s.history == (s.previous,) and s.case.kind == "pair" for s in states)
    assert pool.n_cases == 2 and [s.game_id for s in states] == [0, 1, 2]
    new = aset("assert f(3) == 4")
    assert pool.advance([new, None, states[2].previous], step=1) == [False, True, False]
    g = pool.states()
    assert g[0].turn == 2 and g[0].previous == new and g[0].history == (states[0].history[0], new)
    assert g[1].turn == 1 and g[1].game_id != states[1].game_id and g[1].started_step == 1  # restarted
    assert g[2].turn == 2
    pool.advance([new, None, new], step=2)
    assert pool.advance([new, None, new], step=3) == [True, True, True]
    assert pool.states()[0].turn == 1  # hit max_turns -> fresh game
    assert pool.games_finished == 5 and pool.games_started == 8 and pool.turns_played == 9


def test_pool_start_sets_are_weighted_draws_of_the_tasks_tests():
    """Π_0: a uniformly random number, 0 to mechanism.start_tests_max, of the task's hidden tests."""
    ds = make_dataset(2, with_hard=True)
    cfg = make_config()
    cfg.pool.games_per_step = 60
    states = make_pool(ds, cfg, seed=0).states()
    assert all(s.previous.key <= TESTS.key for s in states)
    assert {len(s.previous) for s in states} == {0, 1, 2, 3}  # start_tests_max 8, three tests per task
    assert all(s.previous.items == tuple(a for a in TESTS.items if a in s.previous.key) for s in states)  # suite order
    cfg.mechanism.start_tests_max = 1
    assert {len(s.previous) for s in make_pool(ds, cfg, seed=0).states()} == {0, 1}
    cfg.mechanism.start_tests_max = 0
    assert {len(s.previous) for s in make_pool(ds, cfg, seed=0).states()} == {0}
    # the same seed deals the same games
    cfg.mechanism.start_tests_max = 8
    again = make_pool(ds, cfg, seed=0).states()
    assert [(s.case.case_id, s.previous) for s in again] == [(s.case.case_id, s.previous) for s in states]
    assert [(s.case.case_id, s.previous) for s in make_pool(ds, cfg, seed=1).states()] != [(s.case.case_id, s.previous) for s in states]
    with pytest.raises(ValueError):
        GamePool(ds, "train", cfg, seed=0, n_games=1)  # no CandidatePool to draw the start sets from


def test_pool_new_state_and_ground_truth():
    ds = make_dataset(1, with_hard=True, with_edge=True)
    cfg = make_config()
    pool = make_pool(ds, cfg, seed=3, n_games=0)  # as the evaluation builds its start sets: no game dealt
    assert pool.states() == [] and pool.games_started == 0
    by_type = {c.pair_type: c for c in ds.cases_for("train")}
    for pair_type, case in by_type.items():
        state = pool.new_state(case, 7, 0)
        assert (state.game_id, state.turn, state.started_step, state.case) == (7, 1, 0, case)
        assert state.task is ds.tasks[case.task_id] and state.history == (state.previous,)
        fracs = state_pass_frac(state, ds)
        assert fracs == [ds.pass_frac(s.solution_id) for s in case.solutions]
        assert state_better_index(state, ds) == fracs.index(max(fracs))
    assert 1.0 in state_pass_frac(pool.new_state(by_type["correct_vs_buggy"], 0, 0), ds)


def test_pool_skip_games_continues_the_sampler_order():
    """A resumed run (pool.skip_games = games the earlier run started) deals the cases the earlier
    run would have dealt next, in the same shuffled order, instead of its first ones again."""
    ds = make_dataset(8, with_hard=True, with_edge=True)  # 8 pairs of each type: no queue is reshuffled below
    cfg = make_config()
    cfg.pool.games_per_step = 2
    first = make_pool(ds, cfg, seed=0)  # 2 games dealt at construction, then 5 more draws
    played = [s.case.case_id for s in first.states()] + [first.sampler.draw().case_id for _ in range(5)]
    resumed = make_pool(ds, cfg, seed=0, skip_games=len(played))
    assert resumed.skipped_games == 7
    upcoming = [first.sampler.draw().case_id for _ in range(2)]
    assert [s.case.case_id for s in resumed.states()] == upcoming
    assert [s.case.case_id for s in resumed.states()] != played[:2]
    assert make_pool(ds, cfg, seed=0).states()[0].case.case_id == played[0]  # skip_games 0: from the top
    # its games are numbered after the earlier run's, and the started count is cumulative
    assert [s.game_id for s in resumed.states()] == [7, 8] and resumed.games_started == 9
