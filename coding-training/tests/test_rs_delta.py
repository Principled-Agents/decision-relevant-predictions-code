"""The R^S_δ check (src/rs_delta.py): the room rule, the supporting sides, the check on reports (the rule-based
judge decides by pass counts), the caps on a refinement, the seeded subsets, the check of played games' final
reports, the records and the summary block."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src import rs_delta as R
from src.data import HiddenTests
from src.judge import FakeJudge
from src.play import GamePlayer, build_starts, summarize_games
from src.policy import FakePolicy
from src.rollout import TurnEngine
from src.sandbox import Outcome, Sandbox
from src.simplicity import Simplicity
from src.utils import JsonlWriter, read_jsonl
from tests.conftest import aset, make_config, make_dataset

# canonical f(x) = x + 1; hard_buggy is x + 1 below 5, else x + 3; buggy is x + 2 everywhere.
# hidden tests: inputs 1, 5, 10 -> f(1) == 2 (hard_buggy passes), f(5) == 6 and f(10) == 11 (hard_buggy fails).
BOTH_PASS = "assert f(1) == 2"
SUPPORTS_CANONICAL = ("assert f(5) == 6", "assert f(10) == 11")


def decision(verdict, margin):
    return SimpleNamespace(verdict=verdict, margin=margin)


def test_room_and_support_rules():
    assert R.SIDES == ("A", "B")
    # room toward A iff the margin can still rise by delta, toward B iff it can still fall by delta
    assert R.has_room(decision("A", 0.6), 0, 0.4) and not R.has_room(decision("A", 0.7), 0, 0.4)
    assert R.has_room(decision("A", 0.7), 1, 0.4) and not R.has_room(decision("B", -0.8), 1, 0.4)
    assert R.has_room(decision("UNCERTAIN", 0.0), 0, 0.5) and R.has_room(decision("UNCERTAIN", 0.0), 1, 0.5)
    assert R.has_room(decision("A", 0.5), 0, 0.5) and not R.has_room(decision("A", 0.5 + 1e-6), 0, 0.5)
    assert R.has_room(decision("A", None), 0, 0.4)
    P, F = Outcome("PASS"), Outcome("FAIL")
    outs = [(P, P, F), (F, P, F)]  # candidate 0: A passes, B fails; 1: both pass; 2: both fail
    assert R.supports(outs, 0, 0) and not R.supports(outs, 0, 1) and not R.supports(outs, 1, 0) and not R.supports(outs, 2, 0) and not R.supports(outs, 2, 1)
    assert R.supports([(F, P), (P, P)], 0, 1) and not R.supports([(F, P), (P, P)], 0, 0)
    assert R.toward(0.3, 0) == 0.3 and R.toward(0.3, 1) == -0.3 and R.toward(None, 1) is None


def build(chat, script=lambda p, k: "", with_edge=False):
    cfg = make_config()
    ds = make_dataset(1, with_hard=True, with_edge=with_edge)
    ds.eval_task_ids = list(ds.train_task_ids)
    engine = TurnEngine(cfg, ds, chat, Sandbox(cfg.sandbox), FakeJudge(cfg.judge), Simplicity(cfg.sandbox.max_asserts),
                        FakePolicy(chat, cfg.agent, script))
    return cfg, ds, engine


def starts_of(ds, cfg, engine, seed=0):
    cases = ds.cases_for("eval", seed=cfg.data.split_seed, pairs_per_type=cfg.data.pairs_per_type)
    return build_starts(ds, cfg, seed, engine.candidate_pool, [c.case_id for c in cases])


def hard_pair_state(ds, cfg, engine):
    """The state of a pair holding the canonical solution and hard_buggy (the task's correct-vs-buggy pair takes
    one of its two buggy solutions, by data.split_seed: the first seed that pairs these two is set)."""
    for seed in range(20):
        cfg.data.split_seed = seed
        for s in starts_of(ds, cfg, engine):
            if {x.origin for x in s.case.solutions} == {"canonical", "hard_buggy"}:
                return s
    raise AssertionError("no canonical-vs-hard_buggy pair")


def fake_game(state, assertions, verdict, margin, branch="new"):
    """A game record with one turn holding the report to check."""
    turn = {"turn": 1, "branch": branch, "assertions": list(assertions), "decision": {"verdict": verdict, "margin": margin}}
    return {"kind": state.case.kind, "pair_type": state.case.pair_type, "better_index": 0, "turns": [turn], "final": turn}


def test_check_rules_out_and_keeps_candidates(chat):
    """Pair canonical vs hard_buggy, the rule-based judge (margins 1, 0, -1). A report both solutions pass is
    UNCERTAIN: the tests the buggy solution fails, added for the canonical one, change it (ruled out). A report
    already decided for the canonical solution has no room on its side and no test supports the other: a candidate
    nothing could be tested on."""
    cfg, ds, engine = build(chat)
    cfg.sandbox.max_asserts = 2  # the report of one leaves room for one more: a random subset of one
    st = hard_pair_state(ds, cfg, engine)
    checker = R.RSDeltaChecker(cfg, engine, seed=0)
    assert checker.delta == cfg.mechanism.margin_delta == 0.5 and checker.answer_tokens == cfg.agent.answer_tokens and checker.max_asserts == 2
    a_idx = [x.origin for x in st.case.solutions].index("canonical")
    a_side, b_side = ("A", "B") if a_idx == 0 else ("B", "A")
    g1 = fake_game(st, [BOTH_PASS], "UNCERTAIN", 0.0)
    g2 = fake_game(st, [SUPPORTS_CANONICAL[0]], a_side, 1.0 if a_idx == 0 else -1.0)
    g3 = fake_game(st, [], "UNCERTAIN", 0.0, branch="malformed")
    r1, r2, r3 = checker.check([(st, g1, 1), (st, g2, 1), (st, g3, 1)])
    # the pool: the three hidden tests, verified on the canonical program; two support the canonical solution
    assert r1["pool"] == {"n_candidates": 3, "n_in_report": 1, "n_supporting": [2, 0] if a_idx == 0 else [0, 2]}
    assert r1["status"] == "ruled_out" and r1["ruled_out_by"] == "dataset" and r1["ruled_out_side"] == a_side and r1["n_tested"] == 1
    canon_side = r1["sides"][a_idx]
    assert canon_side["status"] == "changed" and canon_side["changed"] and canon_side["n_available"] == 2 and canon_side["n_added"] == 1
    assert canon_side["added"][0] in SUPPORTS_CANONICAL and canon_side["assertions"] == [BOTH_PASS] + canon_side["added"]
    assert canon_side["decision"]["verdict"] == a_side and canon_side["decision"]["texts"] and canon_side["margin_shift"] == pytest.approx(1.0)
    assert canon_side["block_tokens"] == len(R.add_answer_text(canon_side["added"]))  # the CharTokenizer: one token per character
    assert r1["limits"] == {"max_asserts": 2, "answer_tokens": cfg.agent.answer_tokens}
    assert len(canon_side["outcomes"]) == 2 and canon_side["outcomes"][a_idx] == ["PASS", "PASS"] and canon_side["outcomes"][1 - a_idx] == ["PASS", "FAIL"]
    other = r1["sides"][1 - a_idx]
    assert other == {"side": b_side, "n_available": 0, "status": "no_assertions"}
    assert r1["decision"] == {"verdict": "UNCERTAIN", "margin": 0.0} and r1["assertions"] == [BOTH_PASS] and r1["turn"] == 1
    assert r1["metric"] == "margin" and r1["delta"] == 0.5
    # decided for the canonical solution: its side has no room, the other has nothing to add
    assert r2["status"] == "candidate" and r2["n_tested"] == 0 and "ruled_out_by" not in r2
    assert [s["status"] for s in r2["sides"]] == (["no_room", "no_assertions"] if a_idx == 0 else ["no_assertions", "no_room"])
    assert r2["pool"]["n_in_report"] == 1 and r2["sides"][a_idx]["n_available"] == 1  # the one supporting test not in the report
    assert r3 == {"turn": 1, "metric": "margin", "delta": 0.5, "decision": {"verdict": "UNCERTAIN", "margin": 0.0}, "assertions": [],
                  "status": "not_checked", "reason": "malformed"}
    assert checker.stats == {"ruled_out": 1, "candidate": 1, "not_checked": 1}
    # a margin within delta of the side's extreme leaves no room; the other side then has nothing to add
    (rm,) = checker.check([(st, fake_game(st, [BOTH_PASS], a_side, 0.7 if a_idx == 0 else -0.7), 1)])
    assert rm["sides"][a_idx]["status"] == "no_room" and rm["status"] == "candidate" and rm["n_tested"] == 0
    # a report decided for the buggy solution (it alone passes a wrong assertion), and a delta of 1.5: one supporting
    # test evens the pass counts, which moves the margin by 1 only, so the report stays a candidate
    cfg.mechanism.margin_delta = 1.5
    g4 = fake_game(st, ["assert f(5) == 8"], b_side, -1.0 if a_idx == 0 else 1.0)
    (rk,) = R.RSDeltaChecker(cfg, engine, seed=0).check([(st, g4, 1)])
    assert rk["status"] == "candidate" and rk["n_tested"] == 1 and rk["sides"][1 - a_idx]["status"] == "no_room"
    assert rk["sides"][a_idx]["status"] == "unchanged" and rk["sides"][a_idx]["changed"] is False
    assert rk["sides"][a_idx]["decision"]["verdict"] == "UNCERTAIN" and rk["sides"][a_idx]["margin_shift"] == pytest.approx(1.0)
    # a task none of whose hidden tests the canonical program passes: nothing to try
    broken = replace(st.task, hidden=HiddenTests("inputs = [[1], [5]]\nresults = [3, 9]\n", 0.0))
    (rn,) = R.RSDeltaChecker(cfg, engine).check([(replace(st, task=replace(broken, task_id="t/broken")), g1, 1)])
    assert rn["status"] == "not_checked" and rn["reason"] == "no_candidates" and "sides" not in rn


def test_refinements_fit_the_report_cap_and_the_answer_budget(chat):
    """The added block is what one `add` answer could carry: the refined set within sandbox.max_asserts, the block
    within agent.answer_tokens (the CharTokenizer: one token per character); nothing fitting is `at_cap`."""
    cfg, ds, engine = build(chat)
    st = hard_pair_state(ds, cfg, engine)
    a_idx = [x.origin for x in st.case.solutions].index("canonical")
    g = fake_game(st, [BOTH_PASS], "UNCERTAIN", 0.0)
    both = len(R.add_answer_text(list(SUPPORTS_CANONICAL)))
    smallest = min(len(R.add_answer_text([a])) for a in SUPPORTS_CANONICAL)
    # room for both
    cfg.agent.answer_tokens = both
    (r,) = R.RSDeltaChecker(cfg, engine).check([(st, g, 1)])
    assert r["sides"][a_idx]["n_added"] == 2 and r["sides"][a_idx]["block_tokens"] == both and r["status"] == "ruled_out"
    assert r["sides"][a_idx]["added"] == list(SUPPORTS_CANONICAL)  # in suite order
    # the budget holds one assertion but not two: a random one is added
    cfg.agent.answer_tokens = both - 1
    (r,) = R.RSDeltaChecker(cfg, engine).check([(st, g, 1)])
    assert r["sides"][a_idx]["n_added"] == 1 and r["sides"][a_idx]["block_tokens"] <= both - 1 and r["limits"]["answer_tokens"] == both - 1
    # too small for any: at_cap, and the report stays a candidate nothing could be tested on
    cfg.agent.answer_tokens = smallest - 1
    (r,) = R.RSDeltaChecker(cfg, engine).check([(st, g, 1)])
    assert r["sides"][a_idx]["status"] == "at_cap" and r["sides"][a_idx]["n_available"] == 2 and r["status"] == "candidate" and r["n_tested"] == 0
    # the report already at the assertion cap
    cfg.agent.answer_tokens = 1000
    cfg.sandbox.max_asserts = 1
    (r,) = R.RSDeltaChecker(cfg, engine).check([(st, g, 1)])
    assert r["sides"][a_idx]["status"] == "at_cap" and r["limits"]["max_asserts"] == 1


def test_subsets_are_drawn_from_the_checkers_seed(chat):
    """When more candidates support a side than fit, the subset comes from the checker's own generator: the same
    seed selects the same subsets over a run of checks, in suite order, and uses the generator only for sides that
    have both room and candidates."""
    import random

    cfg, ds, engine = build(chat)
    checker = R.RSDeltaChecker(cfg, engine, seed=3)
    available = [f"assert f({i}) == {i + 1}" for i in range(20)]
    report = aset("assert f(100) == 101", "assert f(101) == 102")
    picks = [checker.select(available, report) for _ in range(5)]
    assert all(len(p) == cfg.sandbox.max_asserts - 2 and p == sorted(p, key=available.index) for p in picks)
    assert len({tuple(p) for p in picks}) > 1
    again = R.RSDeltaChecker(cfg, engine, seed=3)
    assert [again.select(available, report) for _ in range(5)] == picks
    other = R.RSDeltaChecker(cfg, engine, seed=4)
    assert [other.select(available, report) for _ in range(5)] != picks
    # the draw: one shuffle of the available candidates, taken in that order while they fit
    rng = random.Random(3)
    order = list(available)
    rng.shuffle(order)
    assert picks[0] == sorted(order[:6], key=available.index)
    # all of them when they all fit; nothing, and no draw, when there is no room or nothing to add
    state = checker.rng.getstate()
    assert checker.select(available[:3], report) == available[:3]
    assert checker.rng.getstate() != state
    state = checker.rng.getstate()
    assert checker.select([], report) == [] and checker.select(available, aset(*available[:8])) == []
    assert checker.rng.getstate() == state


def test_game_player_checks_the_final_report(chat, tmp_path):
    """The player checks every finished game's final report, and the summary holds the block."""
    cfg, ds, engine = build(chat, lambda p, k: f"ACTION: new\n```python\n{BOTH_PASS}\n```", with_edge=True)  # one pair of each type
    starts = starts_of(ds, cfg, engine)
    records = JsonlWriter(tmp_path / "a.jsonl")
    games = GamePlayer(cfg, engine, records, R.RSDeltaChecker(cfg, engine)).play(starts)
    records.close()
    assert len(games) == 2 and list(read_jsonl(tmp_path / "a.jsonl")) == games
    for g in games:
        r = g["rs_delta"]
        origins = [sid.split("#")[1] for sid in g["solution_ids"]]
        assert r["turn"] == len(g["turns"]) and r["assertions"] == g["final"]["assertions"] == [BOTH_PASS]
        assert r["decision"] == {k: g["final"]["decision"][k] for k in ("verdict", "margin")}
        if "buggy" in origins:  # x + 2 fails the report, so it is decided against it: no room there, nothing for the other side
            assert r["status"] == "candidate" and r["n_tested"] == 0
            assert sorted(s["status"] for s in r["sides"]) == ["no_assertions", "no_room"]
        else:  # both pass the report (UNCERTAIN); the tests one of them fails flip the decision
            assert r["status"] == "ruled_out" and r["ruled_out_by"] == "dataset" and r["n_tested"] >= 1
            assert r["ruled_out_side"] == "AB"[g["better_index"]]
            flipped = r["sides"][g["better_index"]]
            assert flipped["status"] == "changed" and flipped["decision"]["verdict"] == r["ruled_out_side"] and flipped["decision"]["texts"]
    s = summarize_games(games)["rs_delta"]
    assert s["n_games"] == 2 and s["n_checked"] == 2 and s["n_not_checked"] == 0 and s["not_checked_reasons"] == {}
    assert s["candidate_frac"] + s["ruled_out_frac"] == 1.0 and s == R.summarize_rs_delta(games)


def test_summary_block():
    def game(status, pair_type="correct_vs_buggy", better=0, verdict="A", margin=1.0, **extra):
        rec = {"turn": 1, "status": status, "decision": {"verdict": verdict, "margin": margin}, **extra}
        turn = {"turn": 1, "branch": "new", "assertions": ["assert 1"], "decision": {"verdict": verdict, "margin": margin}, "char_count": 8}
        return {"kind": "pair", "pair_type": pair_type, "better_index": better, "is_correct": [True, False], "pass_frac": [1.0, 0.5],
                "solution_ids": ["a", "b"], "turns": [turn], "final": turn, "rs_delta": rec}

    games = [game("candidate", n_tested=1, sides=[{"side": "A", "status": "no_room", "n_available": 0}, {"side": "B", "status": "unchanged", "n_available": 3, "margin_shift": -0.2}]),
             game("candidate", n_tested=0, sides=[{"side": "A", "status": "no_room", "n_available": 0}, {"side": "B", "status": "no_assertions", "n_available": 0}]),
             game("ruled_out", "buggy_vs_buggy", 1, "B", -1.0, ruled_out_by="dataset", ruled_out_side="A", n_tested=2,
                  sides=[{"side": "A", "status": "changed", "n_available": 2, "margin_shift": 0.9}, {"side": "B", "status": "undecided", "n_available": 1}]),
             game("ruled_out", "buggy_vs_buggy", 1, "UNCERTAIN", 0.0, ruled_out_by="dataset", ruled_out_side="B", n_tested=1,
                  sides=[{"side": "A", "status": "at_cap", "n_available": 4}, {"side": "B", "status": "changed", "n_available": 2, "margin_shift": 0.6}]),
             game("not_checked", reason="malformed"),
             {"kind": "pair", "pair_type": "correct_vs_buggy", "better_index": 0, "turns": [], "final": None}]
    s = R.summarize_rs_delta(games)
    assert s["n_games"] == 5 and s["n_checked"] == 4 and s["n_not_checked"] == 1 and s["not_checked_reasons"] == {"malformed": 1}
    assert s["candidate_frac"] == 0.5 and s["ruled_out_frac"] == 0.5
    assert s["candidate_untested_frac"] == 0.25 and s["sides_tested_mean"] == 1.0
    assert s["side_status_counts"] == {"changed": 2, "unchanged": 1, "no_room": 2, "no_assertions": 1, "at_cap": 1, "undecided": 1}
    assert s["margin_shift_toward_side_mean"] == pytest.approx((0.9 - 0.2 + 0.6) / 3)
    # the checked reports' own decisions against the ground truth, for the candidates and for the ruled-out reports
    assert s["candidate"] == {"n": 2, "malformed_frac": 0.0, "margin_mean": 1.0, "margin_toward_truth_mean": 1.0, "margin_abs_mean": 1.0}
    assert s["ruled_out"] == {"n": 2, "malformed_frac": 0.0, "margin_mean": -0.5, "margin_toward_truth_mean": 0.5, "margin_abs_mean": 0.5}
    assert s["by_pair_type"]["correct_vs_buggy"] == {"n_games": 3, "n_checked": 2, "n_not_checked": 1, "candidate_frac": 1.0, "ruled_out_frac": 0.0,
                                                    "candidate_untested_frac": 0.5}
    assert s["by_pair_type"]["buggy_vs_buggy"]["ruled_out_frac"] == 1.0
    assert R.describe(s) == "4 checked: candidates 0.50, ruled out 0.50, untested candidates 0.25; 1 not checked"
    assert json.dumps(s)  # serializable
    # nothing checked
    s = R.summarize_rs_delta(games[4:])
    assert s == {"n_games": 1, "n_checked": 0, "n_not_checked": 1, "not_checked_reasons": {"malformed": 1}}
    assert R.describe(s) == "no reports checked" and R.describe({}) == "no reports checked" and R.summarize_rs_delta(games[5:]) == {}
