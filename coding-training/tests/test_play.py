"""Full games through GamePlayer (src/play.py): the records, the turn cap, the summary, the start sets of a case
list, and the evaluation entry point's run directory."""

import json

import pytest

from src import evaluate
from src.judge import FakeJudge
from src.play import GamePlayer, build_starts, read_case_ids, summarize_games
from src.policy import FakePolicy
from src.rollout import TurnEngine
from src.rs_delta import RSDeltaChecker
from src.sandbox import Sandbox
from src.simplicity import Simplicity
from src.utils import JsonlWriter, read_jsonl
from tests.conftest import CharTokenizer, make_config, make_dataset

X, Y = "assert f(2) == 3", "assert f(3) == 4"  # valid, and not among the tiny tasks' hidden tests (inputs 1, 5, 10)

GAME_KEYS = {"game_id", "case_id", "kind", "pair_type", "task_id", "solution_ids", "is_correct", "pass_frac", "better_index",
             "ground_truth", "start", "start_verdict", "turns", "terminated_naturally", "final", "rs_delta"}
TURN_KEYS = {"branch", "error", "assertions", "outcomes", "decision", "terminated", "reasoning_chars", "completion_tokens",
             "reasoning_tokens", "thinking_truncated", "answer_truncated", "simplicity", "char_count", "completion",
             "turn", "prompt", "previous", "prev_verdict", "prev_margin", "flipped"}


def new_then_done(prompt_text: str, k: int) -> str:
    """Reports {X} once, then `done`."""
    if f"`{X}`" in prompt_text:
        return "<think>nothing to add</think>\nACTION: done"
    return f"<think>try 2</think>\nACTION: new\n```python\n{X}\n```"


def alternating(prompt_text: str, k: int) -> str:
    """{X, Y} after a set without Y, {X} after a set with it: sets of two sizes in turn, so no game terminates."""
    listed = X if f"`{Y}`" in prompt_text else f"{X}\n{Y}"
    return f"ACTION: new\n```python\n{listed}\n```"


def build(chat, script_fn, n_tasks=2):
    cfg = make_config()
    ds = make_dataset(n_tasks, with_hard=True, with_edge=True)  # one pair of each type per task
    ds.eval_task_ids = list(ds.train_task_ids)
    engine = TurnEngine(cfg, ds, chat, Sandbox(cfg.sandbox), FakeJudge(cfg.judge), Simplicity(cfg.sandbox.max_asserts),
                        FakePolicy(chat, cfg.agent, script_fn))
    return cfg, ds, engine


def play(cfg, ds, engine, path):
    starts = build_starts(ds, cfg, 0, engine.candidate_pool, [c.case_id for c in ds.cases_for("eval")])
    records = JsonlWriter(path)
    games = GamePlayer(cfg, engine, records, RSDeltaChecker(cfg, engine, seed=0)).play(starts)
    records.close()
    return starts, games


def test_games_are_played_to_termination_and_recorded(chat, tmp_path):
    cfg, ds, engine = build(chat, new_then_done)
    starts, games = play(cfg, ds, engine, tmp_path / "games.jsonl")
    assert len(games) == 4 and sorted(g["game_id"] for g in games) == [0, 1, 2, 3]
    assert list(read_jsonl(tmp_path / "games.jsonl")) == games  # everything written is plain JSON
    for g in games:
        s = starts[g["game_id"]]
        assert set(g) == GAME_KEYS and g["kind"] == "pair" and g["ground_truth"] == "pass_rate"
        assert g["case_id"] == s.case.case_id and g["start"] == list(s.previous.items)
        assert g["solution_ids"] == [x.solution_id for x in s.case.solutions] and len(g["pass_frac"]) == 2
        assert g["better_index"] == (0 if g["pass_frac"][0] > g["pass_frac"][1] else 1)
        assert g["start_verdict"]["verdict"] in ("A", "B", "UNCERTAIN") and g["start_verdict"]["texts"]
        # turn 1 reports {X}, turn 2 repeats it: the termination rule fires on the repeat
        assert [t["branch"] for t in g["turns"]] == ["new", "repeat"] and [t["turn"] for t in g["turns"]] == [1, 2]
        assert g["terminated_naturally"] and g["final"] is g["turns"][-1]
        assert [t["terminated"] for t in g["turns"]] == [False, True]
        t1, t2 = g["turns"]
        assert set(t1) == TURN_KEYS and t1["assertions"] == [X] == t2["assertions"] and t1["error"] is None
        assert t1["previous"] == g["start"] and t2["previous"] == [X]
        assert "ACTION: done" in t1["prompt"] and f"`{X}`" in t2["prompt"] and f"`{X}`" not in t1["prompt"]
        # the raw completion: the reasoning stage, then the answer stage (the scripted policy answers both in full)
        assert t1["completion"] == "<think>try 2</think>" + new_then_done(t1["prompt"], 0)
        assert t1["completion_tokens"] == len(t1["completion"]) and t1["reasoning_tokens"] == len("<think>try 2</think>")
        assert t1["reasoning_chars"] > 0 and not t1["thinking_truncated"] and not t1["answer_truncated"]
        assert t1["simplicity"] == 1 - 1 / cfg.sandbox.max_asserts and t1["char_count"] == len(X)
        # X on each solution (only `buggy`, x + 2, fails it), and the rule-based judge's verdict on those outcomes
        outcomes = [["FAIL"] if sid.endswith("#buggy") else ["PASS"] for sid in g["solution_ids"]]
        assert t1["outcomes"] == outcomes == t2["outcomes"] and t1["decision"]["texts"]
        assert t1["decision"]["verdict"] == {"PASS FAIL": "A", "FAIL PASS": "B"}.get(f"{outcomes[0][0]} {outcomes[1][0]}", "UNCERTAIN")
        assert t1["decision"]["margin"] == {"A": 1.0, "B": -1.0, "UNCERTAIN": 0.0}[t1["decision"]["verdict"]]
        # each turn is compared with the decision before it
        assert (t1["prev_verdict"], t1["prev_margin"]) == (g["start_verdict"]["verdict"], g["start_verdict"]["margin"])
        assert (t2["prev_verdict"], t2["prev_margin"]) == (t1["decision"]["verdict"], t1["decision"]["margin"])
        assert t1["flipped"] == (abs(t1["decision"]["margin"] - g["start_verdict"]["margin"]) >= cfg.mechanism.margin_delta)
        assert not t2["flipped"]
        assert g["rs_delta"]["turn"] == 2 and g["rs_delta"]["assertions"] == [X]  # the check of the final report
    summary = summarize_games(games)
    assert summary["n_games"] == 4 and summary["turns_mean"] == 2.0 and summary["terminated_naturally_frac"] == 1.0
    assert summary["branch_frac"] == {"new": 0.5, "repeat": 0.5} and summary["final_n_asserts_mean"] == 1.0
    assert set(summary["pair_by_type"]) == {"buggy_vs_buggy", "correct_vs_buggy"} and summary["rs_delta"]["n_games"] == 4


def test_games_stop_at_the_turn_cap_and_malformed_reports_stand_for_the_previous_set(chat, tmp_path):
    cfg, ds, engine = build(chat, alternating)
    cfg.eval.max_turns = 3
    _, games = play(cfg, ds, engine, tmp_path / "a.jsonl")
    for g in games:
        assert [len(t["assertions"]) for t in g["turns"]] == [2, 1, 2] and not g["terminated_naturally"]
        assert g["final"] is g["turns"][2] and g["rs_delta"]["turn"] == 3 and not any(t["terminated"] for t in g["turns"])
    assert summarize_games(games)["terminated_naturally_frac"] == 0.0
    # no code block: malformed, the report stands for the start set, and repeating it ends the game
    cfg, ds, engine = build(chat, lambda p, k: "I would check f(2).")
    starts, games = play(cfg, ds, engine, tmp_path / "b.jsonl")
    for g in games:
        (t,) = g["turns"]
        assert t["branch"] == "malformed" and t["error"] and t["assertions"] == g["start"] and t["terminated"]
        assert t["decision"] == g["start_verdict"] and not t["flipped"] and g["terminated_naturally"]
        assert g["rs_delta"]["status"] == "not_checked" and g["rs_delta"]["reason"] == "malformed"
    s = summarize_games(games)
    assert s["turn_malformed_frac"] == 1.0 and s["final_n_asserts_mean"] is None and s["pair"]["malformed_frac"] == 1.0
    assert s["pair"]["start"]["malformed_frac"] == 0.0


def _game(final_branch, verdict, margin=0.0, better_index=1):
    turn = {"branch": final_branch, "assertions": ["assert 1"] if final_branch != "malformed" else [],
            "char_count": 8, "flipped": False, "thinking_truncated": False, "answer_truncated": False,
            "reasoning_chars": 0, "reasoning_tokens": 10, "completion_tokens": 30,
            "decision": {"verdict": verdict, "margin": margin, "defaulted": False, "n_unparsed": 0, "n_truncated": 0}}
    return {"kind": "pair", "pair_type": "correct_vs_buggy", "better_index": better_index, "is_correct": [False, True],
            "pass_frac": [0.5, 1.0], "turns": [turn], "final": turn, "terminated_naturally": True,
            "start_verdict": {"verdict": "UNCERTAIN", "margin": 0.0}}


def test_summary_reads_the_margins():
    # margins in favor of A; the better solution is B (index 1), so toward-truth margins are the negatives
    games = [_game("new", "B", -0.6), _game("new", "A", 0.2), _game("new", "UNCERTAIN", 0.0),
             _game("malformed", "UNCERTAIN", 0.9), _game("new", "A", 0.5, better_index=None)]
    s = summarize_games(games)
    # the pair without a ground truth is dropped from everything and only counted
    assert s["decision_metric"] == "margin" and s["n_games"] == 4 and s["n_no_ground_truth"] == 1
    p = s["pair"]
    assert p["n"] == 4 and p["malformed_frac"] == 0.25 and s["pair_by_type"] == {"correct_vs_buggy": p}
    assert p["margin_mean"] == pytest.approx(-0.4 / 3) and p["margin_toward_truth_mean"] == pytest.approx(0.4 / 3)
    assert p["margin_abs_mean"] == pytest.approx(0.8 / 3) and p["pass_rate_gap_mean"] == 0.5
    assert p["start"]["margin_mean"] == 0.0 and p["first_turn"]["margin_toward_truth_mean"] == pytest.approx(0.4 / 3)
    assert set(p) == {"n", "malformed_frac", "margin_mean", "margin_toward_truth_mean", "margin_abs_mean", "first_turn", "start",
                      "pass_rate_gap_mean"}
    # report content over the well-formed finals, generation statistics over all turns
    assert s["final_n_asserts_mean"] == 1.0 and s["final_char_count_mean"] == 8.0 and s["turn_malformed_frac"] == 0.25
    assert s["turns_mean"] == 1.0 and s["terminated_naturally_frac"] == 1.0 and s["turn_flip_frac"] == 0.0
    assert s["turn_reasoning_tokens_mean"] == 10.0 and s["turn_completion_tokens_mean"] == 30.0
    assert s["branch_frac"] == {"new": 0.75, "malformed": 0.25} and s["judge_defaulted_frac"] == 0.0
    assert set(s) == {"n_games", "n_no_ground_truth", "decision_metric", "terminated_naturally_frac", "turns_mean",
                      "final_n_asserts_mean", "final_char_count_mean", "turn_flip_frac", "turn_malformed_frac",
                      "turn_thinking_truncated_frac", "turn_reasoning_tokens_mean", "turn_completion_tokens_mean",
                      "turn_answer_truncated_frac", "turn_reasoning_chars_mean", "judge_defaulted_frac",
                      "judge_unparsed_votes", "judge_truncated_votes", "branch_frac", "pair", "pair_by_type"}
    assert summarize_games([_game("new", "A", 0.5, better_index=None)]) == {"n_games": 0, "n_no_ground_truth": 1,
                                                                            "decision_metric": "margin"}
    assert json.dumps(s)  # serializable


def test_build_starts_from_a_case_list(chat, tmp_path):
    """eval.case_file: exactly the listed pairs, one game each, in order, from either split; the same list and seed
    give the same starting sets; an unknown id is refused."""
    cfg, ds, engine = build(chat, new_then_done, n_tasks=4)
    ds.eval_task_ids, ds.train_task_ids = ds.train_task_ids[:1], ds.train_task_ids[1:]
    every = ds.cases_for("all", seed=cfg.data.split_seed, pairs_per_type=cfg.data.pairs_per_type)
    held = {c.case_id for c in ds.cases_for("eval", seed=cfg.data.split_seed, pairs_per_type=cfg.data.pairs_per_type)}
    assert len(every) == 8 and len(held) == 2
    picked = [c.case_id for c in every if c.case_id not in held][:2] + [c.case_id for c in every if c.case_id in held][:1]
    f = tmp_path / "pairs.txt"
    f.write_text("# three pairs\n" + picked[0] + "\n" + json.dumps({"case_id": picked[1]}) + "\n\n" + picked[2] + "\n")
    ids = read_case_ids(f)
    assert ids == picked
    starts = build_starts(ds, cfg, 0, engine.candidate_pool, ids)
    assert [s.case.case_id for s in starts] == ids and [s.game_id for s in starts] == [0, 1, 2]
    assert all(s.turn == 1 and s.history == (s.previous,) for s in starts)
    again = build_starts(ds, cfg, 0, engine.candidate_pool, ids)
    assert [s.previous for s in starts] == [s.previous for s in again]
    # the start sets are draws of the task's hidden tests, different under another seed
    many = [c.case_id for c in every] * 8
    draws = [[s.previous for s in build_starts(ds, cfg, seed, engine.candidate_pool, many)] for seed in (0, 1)]
    assert draws[0] != draws[1] and {len(p) for p in draws[0]} == {0, 1, 2, 3}
    with pytest.raises(ValueError):
        build_starts(ds, cfg, 0, engine.candidate_pool, ["no such pair"])


def test_evaluate_plays_the_case_file_into_a_run_dir(tmp_path, monkeypatch):
    """src.evaluate.main with a scripted policy and the rule-based judge: the run directory it leaves."""
    import transformers

    cfg = make_config()
    ds = make_dataset(2, with_hard=True, with_edge=True)
    ds.eval_task_ids = list(ds.train_task_ids)
    case_file = tmp_path / "pairs.jsonl"
    case_file.write_text("".join(json.dumps({"case_id": c.case_id}) + "\n" for c in ds.cases_for("eval")))
    cfg.paths.artifacts_root, cfg.paths.run_name = str(tmp_path / "artifacts"), "eval_tiny"
    cfg.eval.case_file = str(case_file)
    monkeypatch.setattr(evaluate, "load_dataset", lambda data_cfg: ds)
    monkeypatch.setattr(evaluate, "ensure_quality", lambda *a: None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: CharTokenizer())
    monkeypatch.setattr(evaluate, "make_policy", lambda cfg, chat, run_dir: FakePolicy(chat, cfg.agent, new_then_done))
    run_dir = evaluate.main(cfg)
    assert run_dir == tmp_path / "artifacts" / "runs" / "eval_tiny"
    games = list(read_jsonl(run_dir / "eval" / "games.jsonl"))
    assert len(games) == 4 and all(set(g) == GAME_KEYS and len(g["turns"]) == 2 for g in games)
    summary = json.load(open(run_dir / "eval" / "summary.json"))
    assert summary["n_games"] == 4 and summary["rs_delta"]["n_games"] == 4 and summary["judge_stats"]["decisions"] > 0
    assert {k: v for k, v in summary.items() if k != "judge_stats"} == json.loads(json.dumps(summarize_games(games)))
    cache = list(read_jsonl(run_dir / "judge_cache.jsonl"))
    assert len(cache) == summary["judge_stats"]["decisions"] and all("texts" not in e and len(e["programs"]) == 2 for e in cache)
    assert (run_dir / "config.yaml").exists() and (run_dir / "logs" / "run.log").exists()


def test_evaluate_refuses_an_unknown_backend(chat):
    cfg = make_config()
    cfg.eval.backend = "elsewhere"
    with pytest.raises(ValueError, match="unknown eval backend"):
        evaluate.make_policy(cfg, chat)
