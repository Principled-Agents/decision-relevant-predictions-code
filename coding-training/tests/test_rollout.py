import json
import threading
from dataclasses import replace

import pytest

from src.data import PASS_RATE
from src.judge import FakeJudge
from src.policy import ChatTokenizer, FakePolicy
from src.pool import GamePool
from src.rollout import (
    EXTRA_COLUMNS,
    SECTIONS,
    TurnCollector,
    TurnEngine,
    flatten,
    judged_of,
    make_reward_func,
    successor_state,
    summarize_finished,
)
from src.sandbox import Sandbox
from src.simplicity import Simplicity
from tests.conftest import ThinkOpenTokenizer, aset, make_config, make_dataset

GOOD_ASSERT = "assert f(1) == 2"   # passes on the correct solution, fails on the buggy one
WRONG_ASSERT = "assert f(0) == 0"  # a wrong expectation: fails on both


def script(prompt_text: str, k: int) -> str:
    """Candidate k: 0 done, 1 the distinguishing assert, 2 the wrong assert, 3 malformed."""
    if k == 0:
        return "<think>hmm</think>\nACTION: done\n"
    if k == 1:
        return f"ACTION: new\n```python\n{GOOD_ASSERT}\n```"
    if k == 2:
        return f"ACTION: new\n```python\n{WRONG_ASSERT}\n```"
    return "I refuse to answer in the format."


def build(chat, script_fn=script, n_tasks=2):
    """Two games, each on the correct-vs-buggy pair of its own task, starting from the empty set."""
    cfg = make_config()
    cfg.mechanism.start_tests_max = 0
    ds = make_dataset(n_tasks)
    for i, task_id in enumerate(sorted(ds.tasks)):  # a description per task, so the games' prompts differ
        ds.tasks[task_id] = replace(ds.tasks[task_id], description=ds.tasks[task_id].description + f"\n\nThis is task {i}.")
    engine = TurnEngine(cfg, ds, chat, Sandbox(cfg.sandbox), FakeJudge(cfg.judge), Simplicity(cfg.sandbox.max_asserts),
                        FakePolicy(chat, cfg.agent, script_fn))
    pool = GamePool(ds, "train", cfg, seed=0, candidate_pool=engine.candidate_pool)
    return cfg, ds, engine, pool, TurnCollector(cfg, engine, pool, seed=0)


@pytest.fixture
def setup(chat):
    return build(chat)


def correct_margin(state) -> float:
    """The fake judge's margin when it picks the correct solution: +1 when that is A, -1 when it is B."""
    return 1.0 if state.case.solutions[0].is_correct else -1.0


def test_thinking_cutoff_is_malformed():
    """A report whose reasoning hit the budget is malformed, whatever the forced answer says; the budget note
    says so."""
    def script_fn(prompt_text, k):
        if "</think>" in prompt_text:  # the answer stage, after the forced cutoff
            return f"ACTION: new\n```python\n{GOOD_ASSERT}\n```"
        return "x" * 500  # reasoning that never closes the tag

    cfg, ds, engine, pool, collector = build(ChatTokenizer(ThinkOpenTokenizer()), script_fn=script_fn)
    cfg.agent.thinking_budget_tokens = 50
    engine.policy = FakePolicy(engine.chat, cfg.agent, script_fn)
    state = pool.states()[0]
    (r,) = engine.sample_reports([state], 1)[0]
    assert r.sample.thinking_truncated and r.malformed and r.branch_label == "malformed"
    assert r.parsed.error == "reasoning hit the thinking budget of 50 tokens" and r.partition == state.previous
    assert r.terminated  # a malformed report stands for the previous set, which ends the game
    assert "your answer is rejected" in r.prompt_text and "about 50 tokens" in r.prompt_text


def test_collect_rewards(setup):
    cfg, ds, engine, pool, collector = setup
    states = pool.states()
    assert [s.case.pair_type for s in states] == ["correct_vs_buggy"] * 2 and all(len(s.previous) == 0 for s in states)
    scored, chosen = collector.collect(states, 4)
    s1 = engine.simplicity.of_size(1)
    assert s1 == 1 - 1 / cfg.sandbox.max_asserts
    for state, sg in zip(states, scored):
        won = correct_margin(state)
        # the empty start set: the judge has nothing to prefer either solution by
        assert all(c.prev_verdict == "UNCERTAIN" and c.prev_margin == 0.0 and c.simplicity_prev == 1.0 for c in sg)
        # done: the same set again, which ends the game
        assert sg[0].reward == pytest.approx(0.0) and sg[0].report.terminated and not sg[0].indicator_prev
        assert sg[0].continuations == [] and sg[0].next_penalties == []  # terminated: no continuation sampled
        # the distinguishing assert moves the margin by 1 >= margin_delta: the bonus 2 + S(Π_0) + S(Π_1)
        assert sg[1].report.decision.margin == won and sg[1].indicator_prev
        assert sg[1].reward == pytest.approx(s1 - 1.0 + 2.0 + 1.0 + s1) and sg[1].simplicity == s1
        assert sg[1].continuations and sg[1].next_penalties == [0.0]  # the continuation repeats the set
        # the wrong assert fails on both: no change of decision, a less simple set
        assert sg[2].report.decision.verdict == "UNCERTAIN" and not sg[2].indicator_prev
        assert sg[2].reward == pytest.approx(s1 - 1.0)
        # malformed: the penalty, and the previous set stands
        assert sg[3].reward == cfg.mechanism.malformed_penalty and sg[3].report.malformed and sg[3].report.terminated
        assert sg[3].report.partition == state.previous and sg[3].report.decision.verdict == "UNCERTAIN"
    m = collector.last_metrics
    assert m["report/malformed_frac"] == 0.25 and m["report/branch_repeat_frac"] == 0.25 and m["report/branch_new_frac"] == 0.5
    assert m["report/terminated_frac"] == 0.5 and m["report/n_asserts_mean"] == 0.5 and m["report/turn_mean"] == 1.0
    assert m["reward/indicator_prev_frac"] == 0.25 and m["reward/next_penalty_mean"] == 0.0
    # the training reward by pair type covers every candidate, the malformed ones included
    assert m["reward/mean_correct_vs_buggy"] == pytest.approx(sum(c.reward for sg in scored for c in sg) / 8)
    assert "reward/mean_buggy_vs_buggy" not in m and "reward/mean" not in m
    # the decisions on all 8 candidates: the margins of the well-formed ones, the malformed ones counted
    assert m["all_turns_verdict/n"] == 8 and m["all_turns_verdict/malformed_frac"] == 0.25
    assert m["all_turns_verdict/margin_mean"] == pytest.approx(sum(correct_margin(s) for s in states) / 6)
    assert m["all_turns_verdict/margin_toward_truth_mean"] == pytest.approx(1 / 3)
    assert m["all_turns_verdict/margin_abs_mean"] == pytest.approx(1 / 3)
    assert m["judge/requests"] >= 1 and m["judge/defaulted_frac"] == 0.0 and "judge/cache_hits" in m
    assert m["gen/thinking_truncated_frac"] == 0.0 and m["sandbox/runs"] >= 1
    # the judge works in the background while the continuations are sampled
    assert {"time/prev_decisions", "time/sample_candidates", "time/judge_candidates", "time/sample_continuations",
            "time/judge_candidates_wait", "time/judge_continuations", "time/collect_total"} <= set(m)
    assert all(k.split("/", 1)[0] in SECTIONS for k in m)
    # finished/*: the same decision block over the games that ended, judged by their final report
    sg = scored[0]
    f = summarize_finished([sg[1], sg[2], sg[3]], ds)
    assert f["finished/n"] == 3 and f["finished/turns_mean"] == 1.0
    assert f["finished/terminated_naturally_frac"] == pytest.approx(1 / 3)  # the malformed report repeats the set
    assert f["finished/malformed_frac"] == pytest.approx(1 / 3) and f["finished/margin_toward_truth_mean"] == 0.5
    assert f["finished/margin_abs_mean"] == 0.5
    assert summarize_finished([], ds) == {}
    only_malformed = summarize_finished([sg[3]], ds)
    assert only_malformed["finished/malformed_frac"] == 1.0 and "finished/margin_mean" not in only_malformed
    j = judged_of(sg[1], ds)
    assert (j.malformed, j.verdict, j.margin, j.better_index) == (False, "AB"[j.better_index], correct_margin(states[0]),
                                                                  0 if states[0].case.solutions[0].is_correct else 1)
    assert judged_of(sg[3], ds).malformed


def test_judge_requests_carry_the_programs(setup):
    cfg, ds, engine, pool, collector = setup
    state = pool.states()[0]
    request = engine.judge_request(state, state.previous, ((), ()))
    assert request.programs == tuple(sol.program for sol in state.case.solutions) and request.timeout_s == cfg.sandbox.timeout_s
    assert request.task_id == state.task.task_id and request.swapped().programs == request.programs[::-1]
    assert engine.exec_spec(state.task).timeout_s == cfg.sandbox.timeout_s
    decisions = engine.previous_decisions(pool.states())
    assert [d.verdict for d in decisions] == ["UNCERTAIN", "UNCERTAIN"] and engine.judge.n_calls == 2  # the empty sets are judged


def test_pool_advances_by_chosen(setup):
    cfg, ds, engine, pool, collector = setup
    states = pool.states()
    scored, chosen = collector.collect(states, 4)
    n_finished = 0
    for state, sg, idx, new in zip(states, scored, chosen, pool.states()):
        r = sg[idx].report
        if r.terminated:
            assert new.turn == 1 and new.game_id != state.game_id
            n_finished += 1
        else:
            assert new.turn == 2 and new.previous == r.partition and new.game_id == state.game_id
    m = collector.last_metrics
    assert m.get("finished/n", 0) == n_finished and collector.step == 1
    if n_finished:
        assert m["finished/turns_mean"] == 1.0 and m["finished/terminated_naturally_frac"] == 1.0


def test_rollout_contract_both_prompt_layouts(setup):
    cfg, ds, engine, pool, collector = setup
    G = cfg.train.group_size
    states = pool.states()
    out = collector.rollout(["0"] * G + ["1"] * G)
    assert len(out["prompt_ids"]) == len(out["completion_ids"]) == 2 * G
    assert out["logprobs"] is None and len(out["reward"]) == 2 * G and "env_mask" not in out
    assert out["prompt_ids"][0] == out["prompt_ids"][G - 1] and out["prompt_ids"][0] != out["prompt_ids"][G]
    assert set(out["branch"]) == {"repeat", "new", "malformed"}
    assert set(out["verdict"]) == {"UNCERTAIN"} | {"A" if s.case.solutions[0].is_correct else "B" for s in states}
    assert set(out) == {"prompt_ids", "completion_ids", "logprobs", *EXTRA_COLUMNS}
    out2 = collector.rollout(["0", "1"])
    assert len(out2["completion_ids"]) == 2 * G
    with pytest.raises(ValueError):
        collector.rollout(["0"] * 3)
    reward_func = make_reward_func(collector)
    logged = {}
    rewards = reward_func(completions=[""] * (2 * G), reward=out2["reward"], log_metric=lambda k, v: logged.__setitem__(k, v))
    assert rewards == [float(r) for r in out2["reward"]] and "report/malformed_frac" in logged
    assert logged == {k: float(v) for k, v in collector.last_metrics.items()}
    assert all(k.split("/", 1)[0] in SECTIONS for k in logged)


def test_total_assert_cap_counts_previous_set(setup, chat):
    """sandbox.max_asserts caps the whole resulting set: an `add` whose union with the
    previous set exceeds it is malformed, even though the listed block alone is under the cap."""
    cfg, ds, engine, pool, collector = setup
    cfg.sandbox.max_asserts = 2

    def script_cap(prompt_text, k):
        return "ACTION: add\n```python\nassert f(2) == 3\n```" if k == 0 else "ACTION: new\n```python\nassert f(2) == 3\nassert f(3) == 4\n```"

    engine.policy = FakePolicy(chat, cfg.agent, script_cap)
    base = pool.states()[1]
    st = successor_state(base, aset(GOOD_ASSERT, WRONG_ASSERT))  # already at the cap
    assert "At most 2 assertions in all" in engine.prompts_for([st])[1][0]
    scored, _ = collector.collect([st], 2)
    add, new = scored[0]
    assert add.report.malformed and "more than 2 assertions in all (2 previous + 1 listed)" in add.report.parsed.error
    assert add.report.partition == st.previous and add.report.terminated and add.reward == cfg.mechanism.malformed_penalty
    assert not new.report.malformed and len(new.report.partition) == 2  # a `new` set within the cap is fine


def test_refine_and_termination_on_second_turn(setup, chat):
    cfg, ds, engine, pool, collector = setup

    def script2(prompt_text, k):
        return "ACTION: done" if k == 0 else "ACTION: add\n```python\nassert f(2) == 3\n```"

    engine.policy = FakePolicy(chat, cfg.agent, script2)
    base = pool.states()[1]
    st = successor_state(base, aset(GOOD_ASSERT))
    assert st.turn == 2 and st.history == (base.previous, st.previous)
    assert "Previously proposed" in engine.prompts_for([st])[1][0] and GOOD_ASSERT in engine.prompts_for([st])[1][0]
    scored, _ = collector.collect([st], 2)
    rep, ref = scored[0]
    assert rep.report.terminated and rep.report.partition == st.previous and rep.reward == pytest.approx(0.0)
    assert ref.report.partition.items == (GOOD_ASSERT, "assert f(2) == 3") and not ref.report.terminated
    assert ref.prev_margin == correct_margin(st) and ref.indicator_prev is False  # the judge already picks the correct one
    assert ref.reward == pytest.approx(engine.simplicity.of_size(2) - engine.simplicity.of_size(1))  # less simple, no bonus


def test_flatten_columns(setup):
    cfg, ds, engine, pool, collector = setup
    scored, _ = collector.collect(pool.states(), 4)
    p, c, lp, mask, cols = flatten(scored)
    assert len(p) == 8 and all(len(v) == 8 for v in cols.values()) and all(len(m) == len(ids) for m, ids in zip(mask, c))
    assert cols["turn"] == [1] * 8 and set(cols) == set(EXTRA_COLUMNS)
    assert cols["reward"] == [c.reward for sg in scored for c in sg] and cols["n_asserts"] == [0, 1, 1, 0] * 2
    assert cols["assertions_text"][1] == GOOD_ASSERT and cols["malformed"] == [0.0, 0.0, 0.0, 1.0] * 2


def test_training_records_are_summaries(setup, tmp_path):
    """The records of a training run hold no prompt, no raw completion and no raw judge text."""
    from src.utils import JsonlWriter, read_jsonl

    cfg, ds, engine, pool, collector = setup
    states = pool.states()
    collector.records = JsonlWriter(tmp_path / "games.jsonl")
    collector.rollout(["0", "1"])
    recs = list(read_jsonl(tmp_path / "games.jsonl"))
    assert len(recs) == 2
    assert set(recs[0]) == {"step", "game_id", "turn", "case_id", "kind", "pair_type", "solution_ids", "is_correct",
                            "pass_frac", "better_index", "ground_truth", "previous", "prev_verdict", "prev_margin",
                            "chosen", "candidates"}
    for state, rec in zip(states, recs):
        assert (rec["step"], rec["game_id"], rec["turn"], rec["case_id"]) == (1, state.game_id, 1, state.case.case_id)
        assert rec["kind"] == "pair" and rec["pair_type"] == "correct_vs_buggy" and rec["ground_truth"] == PASS_RATE
        assert rec["is_correct"] == [s.is_correct for s in state.case.solutions]
        assert rec["pass_frac"] == [1.0 if s.is_correct else 0.0 for s in state.case.solutions]
        assert rec["better_index"] == rec["is_correct"].index(True)
        assert rec["previous"] == [] and rec["prev_verdict"] == "UNCERTAIN" and rec["prev_margin"] == 0.0
        cand = rec["candidates"]
        assert len(cand) == 4 and rec["chosen"] in range(4)
        assert all(set(c) == {"branch", "error", "assertions", "outcomes", "decision", "terminated", "reasoning_chars",
                              "completion_tokens", "stage1_tokens", "thinking_truncated", "answer_truncated", "reward",
                              "simplicity", "simplicity_prev", "indicator_prev", "next_penalties",
                              "continuations"} for c in cand)
        assert [c["branch"] for c in cand] == ["repeat", "new", "new", "malformed"] and cand[3]["error"] == "no ACTION line"
        assert cand[1]["assertions"] == [GOOD_ASSERT] and sorted(cand[1]["outcomes"]) == [["FAIL"], ["PASS"]]
        assert cand[1]["decision"]["verdict"] == "AB"[rec["better_index"]] and "texts" not in cand[1]["decision"]
        (cont,) = cand[1]["continuations"]
        assert cont["branch"] == "repeat" and cont["assertions"] == [GOOD_ASSERT] and "texts" not in cont["decision"]
        assert "reward" not in cont and "completion" not in cont


def test_env_mask_when_cutoff_forced():
    def script3(prompt_text, k):
        if "</think>" in prompt_text:
            return "\nACTION: done"
        return "x" * 500  # never closes the tag: forced cutoff

    cfg, ds, engine, pool, collector = build(ChatTokenizer(ThinkOpenTokenizer()), script_fn=script3)
    out = collector.rollout(["0", "1"])
    assert "env_mask" in out and all(0 in m for m in out["env_mask"])  # the forced cutoff text is not trained on
    assert all(len(m) == len(ids) for m, ids in zip(out["env_mask"], out["completion_ids"]))
    assert all(t == 1.0 for t in out["thinking_truncated"]) and set(out["branch"]) == {"malformed"}
    assert set(out["reward"]) == {cfg.mechanism.malformed_penalty}


def test_nonrefining_continuation_is_not_judged(chat):
    """A continuation whose set does not refine the candidate's gets no judge
    call and a zero penalty; a refining one is judged, and a change of decision
    costs the candidate 2 + S(Π_i) + S(Π_{i+1})."""
    def script_fn(prompt_text, k):
        if GOOD_ASSERT in prompt_text:  # continuation of the GOOD_ASSERT candidate: replace the set
            return f"ACTION: new\n```python\n{WRONG_ASSERT}\n```"
        if WRONG_ASSERT in prompt_text:  # continuation of the WRONG_ASSERT candidate: refine it
            return f"ACTION: add\n```python\n{GOOD_ASSERT}\n```"
        return script(prompt_text, k)

    cfg, ds, engine, pool, collector = build(chat, script_fn=script_fn)
    calls0 = engine.judge.n_calls
    scored, _ = collector.collect(pool.states()[:1], 4)
    good, wrong = scored[0][1], scored[0][2]
    S = engine.simplicity.of_size
    assert good.continuations[0].decision is None and good.next_penalties == [0.0]
    assert good.reward == pytest.approx(S(1) - 1.0 + 2.0 + 1.0 + S(1))
    assert wrong.continuations[0].decision is not None
    assert wrong.continuations[0].partition == aset(WRONG_ASSERT, GOOD_ASSERT)
    assert wrong.next_penalties == [pytest.approx(2.0 + S(1) + S(2))]  # the refinement changes the decision
    assert wrong.reward == pytest.approx(S(1) - 1.0 - (2.0 + S(1) + S(2)))
    assert collector.last_metrics["reward/next_penalty_mean"] == pytest.approx((2.0 + S(1) + S(2)) / 4)
    rec = collector._candidate_record(good)
    assert rec["continuations"][0]["decision"] is None and rec["continuations"][0]["outcomes"] is not None
    assert engine.judge.n_calls > calls0


# -- streamed steps (the Tinker trainer) -----------------------------------------------------------------------------

class PerPromptCount:
    """A script whose k-th answer to a prompt is script(prompt, k), counted across calls: a batched call (n answers
    at once) and n single calls from several threads get the same answers, in some order."""

    def __init__(self, fn):
        self.fn, self.lock, self.seen = fn, threading.Lock(), {}

    def __call__(self, prompt_text, k):
        with self.lock:
            i = self.seen.get(prompt_text, 0)
            self.seen[prompt_text] = i + 1
        return self.fn(prompt_text, i % 4)


def test_streamed_step_matches_collect(chat):
    """Every candidate its own task (sampled, run, judged, continued as soon as it is in): the same rewards per
    group as the phased collect(), up to the order of a group's candidates."""
    results = []
    for stream in (False, True):
        cfg, ds, engine, pool, collector = build(chat, script_fn=PerPromptCount(script))
        states = pool.states()
        if stream:
            work = collector.begin_step(states, 4)
            collector.advance_step(work)
            scored, chosen = collector.complete_step(work)
        else:
            scored, chosen = collector.collect(states, 4)
        m = collector.last_metrics
        results.append(([sorted(c.reward for c in sg) for sg in scored],
                        sorted((c.report.partition.items, len(c.continuations)) for sg in scored for c in sg),
                        m["reward/mean_correct_vs_buggy"], m["report/malformed_frac"], m["all_turns_verdict/margin_abs_mean"]))
        assert collector.step == 1 and len(chosen) == 2
        assert (("time/candidates" in m) == stream) and (("time/judge_candidates" in m) != stream)
        for state, sg, idx, new in zip(states, scored, chosen, pool.states()):  # the pool advanced by the chosen ones
            assert (new.game_id != state.game_id) == sg[idx].report.terminated
    assert results[0] == results[1]


def test_streamed_steps_overlap(chat, tmp_path):
    """A trainer may start step 2's candidates once step 1's are in (advance_step), before step 1 is scored."""
    from src.utils import JsonlWriter

    cfg, ds, engine, pool, collector = build(chat, script_fn=PerPromptCount(script))
    collector.records = JsonlWriter(tmp_path / "games.jsonl")
    w1 = collector.begin_step(pool.states(), 4)
    collector.advance_step(w1)
    turns_after_1 = [s.turn for s in pool.states()]
    w2 = collector.begin_step(pool.states(), 4)  # step 2 starts from the advanced pool
    scored1, chosen1 = collector.complete_step(w1)
    collector._write_records(w1.states, scored1, chosen1, step=w1.step)
    scored2, chosen2 = collector.complete_step(w2)
    collector._write_records(w2.states, scored2, chosen2, step=w2.step)
    collector.records.close()
    assert (w1.step, w2.step, collector.step) == (1, 2, 2)
    assert [s.turn for s in w2.states] == turns_after_1
    recs = [json.loads(line) for line in (tmp_path / "games.jsonl").read_text().splitlines()]
    assert [r["step"] for r in recs] == [1, 1, 2, 2]


def test_streamed_step_needs_a_concurrent_policy(chat):
    from src.policy import PolicyBackend

    class InProcess(FakePolicy):
        concurrent_ok = PolicyBackend.concurrent_ok  # like the colocated engine

    cfg, ds, engine, pool, collector = build(chat)
    engine.policy = InProcess(chat, cfg.agent, script)
    with pytest.raises(ValueError, match="several threads"):
        collector.begin_step(pool.states(), 4)
