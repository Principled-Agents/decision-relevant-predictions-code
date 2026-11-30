import pytest

from src.decision_stats import Judged, describe, flatten_summary, margin_toward_truth, summarize_decisions


def pair(malformed=False, verdict=None, margin=None, better=1):
    return Judged(malformed, verdict, margin, better_index=better)


def test_margin_toward_truth():
    # margins are in favor of A; toward the truth flips the sign when the better solution is B
    assert margin_toward_truth(pair(margin=0.5, better=0)) == 0.5 and margin_toward_truth(pair(margin=0.5, better=1)) == -0.5
    assert margin_toward_truth(pair(True, "A", 0.5)) is None and margin_toward_truth(pair(margin=0.5, better=None)) is None
    assert margin_toward_truth(pair(verdict="A")) is None


def test_block_never_reads_the_verdict():
    # verdicts contradict the margins on purpose: only the margins may show
    items = [pair(verdict="A", margin=-0.6), pair(verdict="B", margin=0.2), pair(True, "B", 0.9), pair(verdict="A", margin=0.4, better=None),
             pair()]  # the last two are dropped: no ground truth, no decision
    b = summarize_decisions(items)
    assert b == {"n": 3, "malformed_frac": pytest.approx(1 / 3), "margin_mean": pytest.approx(-0.2),
                 "margin_toward_truth_mean": pytest.approx(0.2), "margin_abs_mean": pytest.approx(0.4)}
    assert list(b) == ["n", "malformed_frac", "margin_mean", "margin_toward_truth_mean", "margin_abs_mean"]
    # only malformed: the means are undefined (None), and flatten drops them
    b = summarize_decisions([pair(True, "A", 1.0)])
    assert b == {"n": 1, "malformed_frac": 1.0, "margin_mean": None, "margin_toward_truth_mean": None, "margin_abs_mean": None}
    assert flatten_summary(b, "x/") == {"x/n": 1.0, "x/malformed_frac": 1.0}
    assert summarize_decisions([]) == {"n": 0}


def test_judged_from_game_records():
    game = {"kind": "pair", "better_index": 0, "start_verdict": {"verdict": "UNCERTAIN", "margin": 0.1},
            "turns": [{"branch": "new", "decision": {"verdict": "A", "margin": 0.7}},
                      {"branch": "malformed", "decision": {"verdict": "A", "margin": 0.7}}]}
    assert Judged.from_start(game) == Judged(False, "UNCERTAIN", 0.1, better_index=0)
    assert Judged.from_turn(game, game["turns"][0]) == Judged(False, "A", 0.7, better_index=0)
    assert Judged.from_turn(game, game["turns"][1]) == Judged(True, "A", 0.7, better_index=0)  # the repeated set's decision
    assert Judged.from_turn(game, {"branch": "new", "decision": None}) == Judged(False, better_index=0)
    assert not Judged.from_turn({**game, "better_index": None}, game["turns"][0]).has_truth
    b = summarize_decisions([Judged.from_turn(game, t) for t in game["turns"]])
    assert b == {"n": 2, "malformed_frac": 0.5, "margin_mean": 0.7, "margin_toward_truth_mean": 0.7, "margin_abs_mean": 0.7}


def test_flatten_summary():
    nested = {"n_games": 2, "ground_truth": "pass_rate", "pair": {"n": 2, "margin_mean": None, "start": {"n": 0}}, "flag": True}
    assert flatten_summary(nested) == {"n_games": 2.0, "pair/n": 2.0, "pair/start/n": 0.0, "flag": 1.0}
    assert flatten_summary({"n": 1}, "eval/") == {"eval/n": 1.0}


def test_describe():
    b = summarize_decisions([pair(verdict="B", margin=-1.0), pair(True, "A", 0.0)])
    assert describe(b) == "n 2, malformed 0.50, margin -1.00, toward truth +1.00"
    assert describe(summarize_decisions([pair(True, "A", 0.0)])) == "n 1, malformed 1.00, margin -, toward truth -"
    assert describe({}) == "no judged reports with a ground truth" == describe({"n": 0})
