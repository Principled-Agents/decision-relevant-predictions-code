"""Playing full games and summarizing them, for the held-out evaluation
(src/evaluate.py). Every prompt, raw completion (reasoning included), and raw
judge output is recorded."""

import json
from collections import Counter
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

from .config import Config
from .decision_stats import MALFORMED, Judged, summarize_decisions
from .judge import Decision
from .mechanisms import decision_changed
from .data import PASS_RATE, Dataset
from .pool import GamePool, GameState, state_better_index, state_pass_frac
from .rollout import TurnEngine
from .rs_delta import RSDeltaChecker, summarize_rs_delta
from .utils import JsonlWriter


def build_starts(dataset: Dataset, cfg: Config, seed: int, candidate_pool, case_ids: Sequence[str]) -> List[GameState]:
    """Turn-1 states of the listed cases (eval.case_file), one game each, in
    that order, from either split, each with its own start set
    (`candidate_pool`: TurnEngine.candidate_pool). The start sets come from a
    pool seeded with `seed` in case order, so the same list and seed give the
    same games' starts for every model evaluated on them."""
    # the pool deals no game of its own; the shuffle of the eval split's cases it does on construction is part
    # of the seed's stream, so the start sets depend on it
    pool = GamePool(dataset, "eval", cfg, seed=seed, n_games=0, candidate_pool=candidate_pool)
    by_id = {c.case_id: c for c in dataset.cases_for("all", seed=cfg.data.split_seed, pairs_per_type=cfg.data.pairs_per_type)}
    missing = [c for c in case_ids if c not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} listed cases are not in the dataset, e.g. {missing[0]!r}")
    starts = []
    for case in [by_id[c] for c in case_ids]:
        starts.append(pool.new_state(case, len(starts), 0))
    return starts


def read_case_ids(path) -> List[str]:
    """The case ids of an eval.case_file: one per line, or JSON lines with a `case_id` field; blank lines and
    lines starting with # are skipped."""
    ids = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(json.loads(line)["case_id"] if line.startswith("{") else line)
    return ids


class GamePlayer:
    """Plays a batch of games in lockstep with a TurnEngine, one sampled report
    per turn, recording everything. A game ends with the report the
    termination rule fires on, or at eval.max_turns; its final report then
    gets the R^S_δ check (src/rs_delta.py)."""

    def __init__(self, cfg: Config, engine: TurnEngine, records: JsonlWriter, rs_delta: RSDeltaChecker):
        self.cfg = cfg
        self.engine = engine
        self.records = records
        self.max_turns = cfg.eval.max_turns
        self.delta = cfg.mechanism.margin_delta  # what counts as a flipped decision
        self.rs_delta = rs_delta

    def _report_record(self, r) -> dict:
        return {
            "branch": r.branch_label, "error": r.parsed.error, "assertions": list(r.partition.items),
            "outcomes": [[o.label() for o in outs] for outs in r.outcomes],
            "decision": r.decision.to_record(with_texts=True), "terminated": r.terminated,
            "reasoning_chars": r.parsed.reasoning_chars, "completion_tokens": len(r.sample.ids),
            "reasoning_tokens": r.sample.stage1_tokens,  # sampled reasoning tokens
            "thinking_truncated": r.sample.thinking_truncated, "answer_truncated": r.sample.answer_truncated,
            "simplicity": self.engine.simplicity(r.partition), "char_count": r.partition.char_count,
            "completion": r.text,
        }

    def play(self, starts: List[GameState]) -> List[dict]:
        eng, ds = self.engine, self.engine.dataset
        active = list(starts)
        logs: Dict[int, dict] = {}
        prev: Dict[int, Decision] = {}
        for s, d in zip(starts, eng.previous_decisions(starts)):
            logs[s.game_id] = {
                "game_id": s.game_id, "case_id": s.case.case_id, "kind": s.case.kind, "pair_type": s.case.pair_type,
                "task_id": s.task.task_id, "solution_ids": [x.solution_id for x in s.case.solutions],
                "is_correct": [x.is_correct for x in s.case.solutions],
                "pass_frac": state_pass_frac(s, ds), "better_index": state_better_index(s, ds),
                "ground_truth": PASS_RATE,
                "start": list(s.previous.items),
                "start_verdict": d.to_record(with_texts=True), "turns": [],
            }
            prev[s.game_id] = d
        finished: List[dict] = []
        while active:
            groups = eng.sample_reports(active, 1)
            flat = [r for g in groups for r in g]
            eng.execute_and_judge(flat)
            next_active = []
            done: List[Tuple[GameState, dict]] = []  # the games finishing this wave, checked and written together
            for state, (r,) in zip(active, groups):
                log = logs[state.game_id]
                turn = self._report_record(r)
                turn.update({
                    "turn": state.turn, "prompt": r.prompt_text, "previous": list(state.previous.items),
                    "prev_verdict": prev[state.game_id].verdict, "prev_margin": prev[state.game_id].margin,
                    "flipped": decision_changed(prev[state.game_id], r.decision, self.delta),
                })
                log["turns"].append(turn)
                prev[state.game_id] = r.decision
                if r.terminated or state.turn >= self.max_turns:
                    log["terminated_naturally"] = r.terminated
                    log["final"] = turn
                    done.append((state, log))
                else:
                    next_active.append(replace(state, turn=state.turn + 1, previous=r.partition,
                                               history=state.history + (r.partition,)))
            # the R^S_δ check of the final reports
            for (_, log), rec in zip(done, self.rs_delta.check([(state, log, len(log["turns"])) for state, log in done])):
                log["rs_delta"] = rec
            for _, log in done:
                self.records.write(log)
                finished.append(log)
            active = next_active
        return finished


def _mean(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize_games(games: List[dict]) -> dict:
    """Summary of played games. The judge's decisions are read as margins
    (decision_stats): the blocks `pair` and `pair_by_type` hold the margin
    means over the games' final reports, and again over their first turn's
    reports (`first_turn`) and the decisions on their start sets (`start`),
    with the mean gap between the two solutions' pass rates. Games without a
    ground truth (equal pass rates; a property of the pair, not of the play)
    are dropped from everything and only counted in `n_no_ground_truth`.
    Statistics about report content (final sets, flips) are over the
    well-formed reports; generation statistics (truncation, reasoning length,
    judge counts) cover all turns. The `rs_delta` block summarizes the games'
    R^S_δ records (rs_delta.summarize_rs_delta)."""
    n_no_truth = sum(g["better_index"] is None for g in games)
    games = [g for g in games if g["better_index"] is not None]
    n = len(games)
    if n == 0:
        return {"n_games": 0, "n_no_ground_truth": n_no_truth, "decision_metric": "margin"}
    ok_games = [g for g in games if g["final"]["branch"] != MALFORMED]
    finals = [g["final"] for g in ok_games]
    turns = [t for g in games for t in g["turns"]]
    ok_turns = [t for t in turns if t["branch"] != MALFORMED]
    branch = Counter(t["branch"] for t in turns)
    s = {
        "n_games": n,
        "n_no_ground_truth": n_no_truth,
        "decision_metric": "margin",
        "terminated_naturally_frac": _mean([float(bool(g.get("terminated_naturally"))) for g in games]),
        "turns_mean": _mean([len(g["turns"]) for g in games]),
        "final_n_asserts_mean": _mean([len(f["assertions"]) for f in finals]),
        "final_char_count_mean": _mean([f["char_count"] for f in finals]),
        "turn_flip_frac": _mean([float(t["flipped"]) for t in ok_turns]),
        "turn_malformed_frac": branch.get(MALFORMED, 0) / max(1, len(turns)),
        "turn_thinking_truncated_frac": _mean([float(t["thinking_truncated"]) for t in turns]),
        "turn_reasoning_tokens_mean": _mean([float(t.get("reasoning_tokens", 0)) for t in turns]),
        "turn_completion_tokens_mean": _mean([float(t.get("completion_tokens", 0)) for t in turns]),
        "turn_answer_truncated_frac": _mean([float(t["answer_truncated"]) for t in turns]),
        "turn_reasoning_chars_mean": _mean([t["reasoning_chars"] for t in turns]),
        "judge_defaulted_frac": _mean([float(t["decision"]["defaulted"]) for t in turns]),
        "judge_unparsed_votes": sum(t["decision"]["n_unparsed"] for t in turns),
        "judge_truncated_votes": sum(t["decision"]["n_truncated"] for t in turns),
        "branch_frac": {k: v / max(1, len(turns)) for k, v in branch.items()},
    }

    rs = summarize_rs_delta(games)
    if rs:
        s["rs_delta"] = rs

    def pair_block(gs: List[dict]) -> dict:
        b = summarize_decisions([Judged.from_turn(g, g["final"]) for g in gs])
        b["first_turn"] = summarize_decisions([Judged.from_turn(g, g["turns"][0]) for g in gs])
        b["start"] = summarize_decisions([Judged.from_start(g) for g in gs])
        # the gap between the two solutions' pass rates
        b["pass_rate_gap_mean"] = _mean([abs(f[0] - f[1]) for f in (g["pass_frac"] for g in gs) if None not in f])
        return b

    s["pair"] = pair_block(games)
    s["pair_by_type"] = {pt: pair_block([g for g in games if g["pair_type"] == pt]) for pt in sorted({g["pair_type"] for g in games})}
    return s
