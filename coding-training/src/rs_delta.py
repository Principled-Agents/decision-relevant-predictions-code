"""The R^S_δ check: ruling reports out of the second opinion mechanism's
target set with refinements the dataset supplies.

The paper's target set for the second opinion mechanisms is
    R^S_δ = {Π | d(D(P_Π), D(P_Π')) < δ for every refinement Π' of Π},
the partitions no refinement moves the decision on by δ or more. Membership
cannot be shown from finitely many refinements, but one refinement that does
change the decision refutes it. (How the judge's decision on a report compares
with the ground truth is the rough check of the other target set, R^S_final.)
This module tries the refinements the dataset makes available: the task's
hidden tests as assertions (test_sampler.task_candidates, verified on the
canonical program), added to the report.

For a report Π with decision D, each side (A / B) has its *supporting*
candidates: the assertions that solution passes and the other does not
(fails, errors, times out). The supporting candidates not already in Π are
added and the judge decides on the refined set. The refinement is one the
agent could have reported: the candidates are the hidden tests the quality
score counts (data.quality_max_tests, in suite order), each within
sandbox.max_assert_chars; the refined set holds at most sandbox.max_asserts
assertions; and the added block, as an `add` answer would carry it (the
action line, the fences, the assertions), fits the agent's answer budget
(agent.answer_tokens, counted with the agent's tokenizer). When more
candidates support a side than fit, a seeded random subset that fits is
taken. The decision "changed" when the judge's margins differ by at least
mechanism.margin_delta (mechanisms.decision_changed). A side is skipped when
the decision on Π has no room to move toward it (the margin is within delta
of that side's extreme), when no candidate supports it, or when none fits the
room the report leaves (`at_cap`).

Per game the record `rs_delta` holds the checked turn, the report's decision,
the pool sizes, and per side its status, the assertions added, the refined
set with its outcomes, and the judge's decision on it with the raw outputs;
its status is

  ruled_out    some side changed the decision (ruled_out_by 'dataset', the
               side in ruled_out_side);
  candidate    not ruled out. n_tested is the number of sides the judge was
               asked about (0 when nothing could be tested: a correct-vs-buggy
               pair already decided for the correct solution has no supporting
               candidate for the other side and no room on its own);
  not_checked  with a reason: 'malformed' (the report stands for the previous
               set and is only ever counted as malformed, as in the decision
               statistics), 'no_candidates' (no hidden test the canonical
               program passes can be quoted within the length cap).

The report checked is a game's final one (play.GamePlayer).
summarize_rs_delta builds the summary block over the records.
"""

import random
from collections import Counter
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

from .assertions import AssertionSet
from .config import Config
from .decision_stats import MALFORMED, Judged, summarize_decisions
from .mechanisms import decision_changed
from .pool import GameState
from .sandbox import Outcomes
from .test_sampler import task_candidates

CANDIDATE, RULED_OUT, NOT_CHECKED = "candidate", "ruled_out", "not_checked"
STATUSES = (CANDIDATE, RULED_OUT, NOT_CHECKED)
BY_DATASET = "dataset"  # what ruled a report out (`ruled_out_by`): a refinement from the dataset
SIDES = ("A", "B")  # the two sides a decision can lean toward: the verdicts other than UNCERTAIN
# per side: the judge was asked and the decision changed / did not; skipped for lack of room in the decision,
# of supporting candidates, or of space in the report (the assertion cap or the answer budget); asked but no vote
# parsed (the default verdict says nothing)
CHANGED, UNCHANGED, NO_ROOM, NO_ASSERTIONS, AT_CAP, UNDECIDED = "changed", "unchanged", "no_room", "no_assertions", "at_cap", "undecided"
SIDE_STATUSES = (CHANGED, UNCHANGED, NO_ROOM, NO_ASSERTIONS, AT_CAP, UNDECIDED)
TESTED = (CHANGED, UNCHANGED)
REASON_MALFORMED, REASON_NO_CANDIDATES = "malformed", "no_candidates"


def supports(outcomes: Sequence[Outcomes], i: int, side: int) -> bool:
    """Whether candidate i favors `side`: that solution passes it and the other
    does not."""
    return outcomes[side][i].passed and not outcomes[1 - side][i].passed


def toward(margin: Optional[float], side: int) -> Optional[float]:
    """The margin (A minus B) read in favor of `side`."""
    return None if margin is None else (margin if side == 0 else -margin)


def has_room(decision, side: int, delta: float) -> bool:
    """Whether the decision could still move toward `side` by a decision-changing
    amount: the margin toward the side is at least delta below its maximum of 1."""
    t = toward(decision.margin, side)
    return t is None or 1.0 - t >= delta - 1e-9


def _decision_of(turn: dict) -> SimpleNamespace:
    d = turn.get("decision") or {}
    return SimpleNamespace(verdict=d.get("verdict"), margin=d.get("margin"))


def _brief(turn: dict) -> dict:
    d = turn.get("decision") or {}
    return {"verdict": d.get("verdict"), "margin": d.get("margin")}


def add_answer_text(added: Sequence[str]) -> str:
    """What an `add` answer carrying these assertions looks like (prompts.parse_report's format)."""
    return "ACTION: add\n```python\n" + "\n".join(added) + "\n```"


class RSDeltaChecker:
    """Runs the check on finished games in batches (one sandbox batch for the
    pools, one for the refined sets, one judge batch). The limits on a
    refinement come from the run's config: the candidates from
    data.quality_max_tests and sandbox.max_assert_chars, the set size from
    sandbox.max_asserts, the added block from the agent's answer budget."""

    def __init__(self, cfg: Config, engine, seed: int = 0):
        self.cfg = cfg
        self.engine = engine
        self.delta = cfg.mechanism.margin_delta
        self.rng = random.Random(seed)
        self.max_asserts = cfg.sandbox.max_asserts
        self.answer_tokens = cfg.agent.answer_tokens  # the added block is counted with the agent's tokenizer
        # task_id -> the task's hidden tests as assertions the canonical program passes (within the caps)
        self._candidates: Dict[str, List[str]] = {}
        self.stats: Counter = Counter()

    # -- pools ---------------------------------------------------------------

    def _ensure_candidates(self, tasks: Sequence) -> None:
        """Render and verify the candidates of every task not seen yet, in one sandbox batch."""
        todo = {t.task_id: t for t in tasks if t.task_id not in self._candidates}
        raw = {tid: task_candidates(t, self.cfg.data.quality_max_tests, self.cfg.sandbox.max_assert_chars) for tid, t in todo.items()}
        with_items = [tid for tid in todo if raw[tid]]
        jobs = [(todo[tid].canonical_program, AssertionSet(tuple(raw[tid])), self.engine.exec_spec(todo[tid])) for tid in with_items]
        outs = self.engine.sandbox.run_many(jobs) if jobs else []
        for tid in todo:
            self._candidates[tid] = []
        for tid, out in zip(with_items, outs):
            self._candidates[tid] = [a for a, o in zip(raw[tid], out) if o.passed]

    def pools(self, states: Sequence[GameState]) -> List[Tuple[List[str], List[Outcomes]]]:
        """Per state: the candidate assertions (the verified hidden tests) and their
        outcomes on every solution of the case, run in one sandbox batch."""
        self._ensure_candidates([s.task for s in states])
        out: List[Optional[Tuple[List[str], List[Outcomes]]]] = [None] * len(states)
        jobs, spans = [], []
        for n, s in enumerate(states):
            items = self._candidates[s.task.task_id]
            if not items:
                out[n] = ([], [])
                continue
            spec = self.engine.exec_spec(s.task)
            spans.append((n, len(jobs), len(s.case.solutions), items))
            jobs.extend((sol.program, AssertionSet(tuple(items)), spec) for sol in s.case.solutions)
        outs = self.engine.sandbox.run_many(jobs) if jobs else []
        for n, i, k, items in spans:
            out[n] = (items, list(outs[i:i + k]))
        return out

    # -- the refinement ------------------------------------------------------

    def block_tokens(self, added: Sequence[str]) -> int:
        return len(self.engine.chat.encode(add_answer_text(added)))

    def select(self, available: List[str], report: AssertionSet) -> List[str]:
        """The supporting candidates to add: as many as fit the room the report
        leaves under sandbox.max_asserts and the answer budget, in a seeded
        random order (returned in suite order); all of them when they all fit."""
        room = self.max_asserts - len(report)
        if room <= 0 or not available:
            return []
        order = list(available)
        self.rng.shuffle(order)
        chosen: List[str] = []
        for a in order:
            if len(chosen) >= room:
                break
            if self.block_tokens(chosen + [a]) <= self.answer_tokens:
                chosen.append(a)
        return sorted(chosen, key=available.index)

    # -- the check -----------------------------------------------------------

    def check(self, items: Sequence[Tuple[GameState, dict, int]]) -> List[dict]:
        """One `rs_delta` record per (game state, game record, 1-based turn of the
        report to check)."""
        if not items:
            return []
        pools = self.pools([s for s, _, _ in items])
        recs: List[dict] = []
        pending: List[Tuple[int, int, AssertionSet]] = []  # (item index, side index, refined set)
        for n, ((state, game, turn_idx), (cands, outs)) in enumerate(zip(items, pools)):
            turn = game["turns"][turn_idx - 1]
            rec = {"turn": turn_idx, "metric": "margin", "delta": self.delta, "decision": _brief(turn),
                   "assertions": list(turn["assertions"])}
            if turn["branch"] == MALFORMED:
                rec.update(status=NOT_CHECKED, reason=REASON_MALFORMED)
            elif not cands:
                rec.update(status=NOT_CHECKED, reason=REASON_NO_CANDIDATES)
            else:
                report = AssertionSet(tuple(turn["assertions"]))
                decision = _decision_of(turn)
                sides = []
                for side, name in enumerate(SIDES):
                    available = [a for i, a in enumerate(cands) if supports(outs, i, side) and a not in report.key]
                    srec = {"side": name, "n_available": len(available)}
                    if not has_room(decision, side, self.delta):
                        srec["status"] = NO_ROOM
                    elif not available:
                        srec["status"] = NO_ASSERTIONS
                    else:
                        added = self.select(available, report)
                        if not added:
                            srec["status"] = AT_CAP
                        else:
                            refined = report.union(AssertionSet(tuple(added)))
                            srec.update(n_added=len(added), added=added, assertions=list(refined.items),
                                        block_tokens=self.block_tokens(added))
                            pending.append((n, side, refined))
                    sides.append(srec)
                rec["sides"] = sides
                rec["pool"] = {"n_candidates": len(cands), "n_in_report": sum(a in report.key for a in cands),
                               "n_supporting": [sum(supports(outs, i, side) for i in range(len(cands))) for side in range(2)]}
                rec["limits"] = {"max_asserts": self.max_asserts, "answer_tokens": self.answer_tokens}
            recs.append(rec)
        if pending:
            results = self.engine.evaluate_partitions([(items[n][0], refined) for n, _, refined in pending])
            for (n, side, refined), (outs, d) in zip(pending, results):
                rec, srec = recs[n], recs[n]["sides"][side]
                srec["outcomes"] = [[o.label() for o in per] for per in outs]
                srec["decision"] = d.to_record(with_texts=True)
                if d.defaulted:
                    srec.update(status=UNDECIDED, changed=None)
                    continue
                orig = SimpleNamespace(**rec["decision"])
                changed = decision_changed(orig, d, self.delta)
                srec.update(status=CHANGED if changed else UNCHANGED, changed=changed)
                if orig.margin is not None and d.margin is not None:
                    srec["margin_shift"] = toward(d.margin - orig.margin, side)  # toward the side that was supported
        for rec in recs:
            if "sides" not in rec:
                self.stats[rec["status"]] += 1
                continue
            changed = [s["side"] for s in rec["sides"] if s["status"] == CHANGED]
            rec["n_tested"] = sum(s["status"] in TESTED for s in rec["sides"])
            if changed:
                rec.update(status=RULED_OUT, ruled_out_by=BY_DATASET, ruled_out_side=changed[0])
            else:
                rec["status"] = CANDIDATE
            self.stats[rec["status"]] += 1
        return recs


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _mean(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _fracs(recs: Sequence[dict]) -> dict:
    checked = [r for r in recs if r["status"] in (CANDIDATE, RULED_OUT)]
    n = len(checked)
    out = {"n_games": len(recs), "n_checked": n, "n_not_checked": len(recs) - n}
    if not n:
        return out
    out["candidate_frac"] = sum(r["status"] == CANDIDATE for r in checked) / n
    out["ruled_out_frac"] = sum(r["status"] == RULED_OUT for r in checked) / n
    # candidates nothing could be tested on: no side with both room and a supporting candidate
    out["candidate_untested_frac"] = sum(r["status"] == CANDIDATE and not r.get("n_tested") for r in checked) / n
    return out


def summarize_rs_delta(games: Sequence[dict]) -> dict:
    """The `rs_delta` block of a summary, over the games carrying a record: the
    counts and fractions above (over the checked reports: candidate or ruled
    out), the reasons reports were not checked, the sides' statuses, the
    decision block (decision_stats) of the checked reports' decisions against
    the ground truth for the candidates and for the ruled-out reports, and the
    fractions again per pair type."""
    with_rec = [g for g in games if g.get("rs_delta")]
    if not with_rec:
        return {}
    recs = [g["rs_delta"] for g in with_rec]
    out = _fracs(recs)
    out["not_checked_reasons"] = dict(Counter(r.get("reason") for r in recs if r["status"] == NOT_CHECKED))
    dataset_checked = [r for r in recs if "sides" in r]
    if dataset_checked:
        out["sides_tested_mean"] = _mean([r.get("n_tested", 0) for r in dataset_checked])
        out["side_status_counts"] = {st: sum(s["status"] == st for r in dataset_checked for s in r["sides"]) for st in SIDE_STATUSES}
        shifts = [s["margin_shift"] for r in dataset_checked for s in r["sides"] if s.get("margin_shift") is not None]
        if shifts:
            out["margin_shift_toward_side_mean"] = _mean(shifts)
    for status in (CANDIDATE, RULED_OUT):
        gs = [g for g in with_rec if g["rs_delta"]["status"] == status]
        if gs:
            out[status] = summarize_decisions([Judged.from_turn(g, g["turns"][g["rs_delta"]["turn"] - 1]) for g in gs])
    pair_types = sorted({g["pair_type"] for g in with_rec if g.get("pair_type")})
    if len(pair_types) > 1:
        out["by_pair_type"] = {pt: _fracs([g["rs_delta"] for g in with_rec if g.get("pair_type") == pt]) for pt in pair_types}
    return out


def describe(block: dict) -> str:
    """One line for logs."""
    if not block or not block.get("n_checked"):
        return "no reports checked"
    return (f"{block['n_checked']} checked: candidates {block['candidate_frac']:.2f}, ruled out {block['ruled_out_frac']:.2f}, "
            f"untested candidates {block['candidate_untested_frac']:.2f}; {block['n_not_checked']} not checked")
