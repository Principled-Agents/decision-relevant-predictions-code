"""Step 5 of the dataset: the tasks' split and the pairs of buggy solutions.

    python scripts/data/build_pairs.py

From the selected solutions (data/evalplus/solutions.jsonl, select_samples.py):

1. Each solution's program is normalized once more (evalplus.usable; the normalization
   is not idempotent, and the experiments played the twice-normalized programs).
2. Its scores are read over the task's kept tests (test_groups.jsonl) off its record in
   scores_all.jsonl.gz (found by the hash of its program, or of the program as selected):
   a kept test counts when the run reached it and did not time out on it; the pass rate
   is the fraction of the counted kept tests it passes. A solution is correct when it
   passes all of them; one without a counted test is dropped. At most 8 correct and 24
   buggy solutions per task are kept, in id order.
3. The tasks are split at random (seed 0): a fifth (33 tasks) for the eval split, the
   rest (130) for the train split.
4. Per task, the solutions are paired so that each is in at most one pair (disjoint_pairs):
   with C correct and B buggy solutions, n = min(C, B // 3, 8) correct-vs-buggy pairs and
   n buggy-vs-buggy pairs. Only the buggy-vs-buggy pairs are written: the experiments
   compare two buggy solutions. A pair's order (which solution is A) is drawn per pair.

Writes data/tasks.jsonl (per task: its split, entry point and description, and the
program the labeller checks the hidden tests' expectations with: the task's first
correct solution, or the canonical solution when it has none) and data/pairs.jsonl (per
pair: its id `<task_id>#<A's id>|<B's id>`, the task, and both solutions with their
program and pass rate), the pairs in task order.
"""

import collections
import gzip
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drp_coding.data import DATA, PAIRS, TASKS, write_jsonl  # noqa: E402
from drp_coding.evalplus import (  # noqa: E402
    EVALPLUS, canonical_source, description, load_tasks, normalize_program, program_hash, usable,
)

MAX_CORRECT, MAX_BUGGY = 8, 24
EVAL_FRACTION = 0.2
PAIRS_PER_TYPE = 8
SEED = 0


def kept_score(full: dict, kept: Sequence[int]) -> dict:
    """A solution's scores on the kept tests (sorted suite indices) from its record on the
    whole suite: the tests it timed out on or did not reach are not counted."""
    excluded = set(full.get("timed_out", []))
    failed = set(full.get("failed", []))
    reached = full["total"] + len(excluded)
    n_excluded = sum(1 for i in kept if i in excluded or i >= reached)
    n_failed = sum(1 for i in kept if i in failed and i not in excluded and i < reached)
    total = len(kept) - n_excluded
    return {"passed": total - n_failed, "total": total}


def disjoint_pairs(group: List[dict], rng: random.Random):
    """The pairs of one task's solutions (sorted by id), each solution in at most one: the
    correct and the buggy ones each in a seeded random order; n = min(C, B // 3, 8)
    correct-vs-buggy pairs (correct k with buggy k) and n buggy-vs-buggy pairs (the next 2n
    buggy ones). A task with C, B >= 1 but n = 0 gets one correct-vs-buggy pair; a task
    with no correct solution up to 8 buggy-vs-buggy pairs."""
    correct = [s for s in group if s["is_correct"]]
    buggy = [s for s in group if not s["is_correct"]]
    rng.shuffle(correct)
    rng.shuffle(buggy)
    n = min(len(correct), len(buggy) // 3, PAIRS_PER_TYPE)
    x = y = n
    if n == 0:
        if correct and buggy:
            x = 1
        elif not correct:
            y = min(len(buggy) // 2, PAIRS_PER_TYPE)
    return ([(correct[k], buggy[k]) for k in range(x)],
            [(buggy[x + 2 * k], buggy[x + 2 * k + 1]) for k in range(y)])


def main():
    if sys.version_info[:2] != (3, 12):
        print("note: the shipped data/pairs.jsonl was built with Python 3.12; under another version, two "
              "programs' f-strings come out in another form (README: The dataset)", file=sys.stderr)
    tasks = load_tasks()
    with (EVALPLUS / "test_groups.jsonl").open(encoding="utf-8") as f:
        kept = {rec["task_id"]: sorted(rec["kept"]) for rec in map(json.loads, f)}
    full = {}
    with gzip.open(EVALPLUS / "scores_all.jsonl.gz", "rt", encoding="utf-8") as f:
        for rec in map(json.loads, f):
            sid, h = rec["key"].split("|", 2)[:2]
            full[f"{sid.rsplit('#', 1)[0]}|{h}"] = rec

    counts = collections.Counter()
    solutions: List[dict] = []
    with (EVALPLUS / "solutions.jsonl").open(encoding="utf-8") as f:
        selected = [json.loads(line) for line in f]
    for rec in selected:
        t = rec["task_id"]
        if t not in tasks or t not in kept:
            continue
        for label in ("correct", "incorrect"):
            for sol in rec[label]:
                program, why = usable(sol["program"], tasks[t]["entry_point"])
                if program is None:
                    counts[why] += 1
                    continue
                score = full.get(f"{t}|{program_hash(program)}") or full.get(f"{t}|{program_hash(sol['program'])}")
                q = kept_score(score, kept[t]) if score is not None else None
                if q is None or q["total"] == 0:
                    counts["unscored"] += 1
                    continue
                is_correct = q["passed"] == q["total"]
                counts["relabelled"] += is_correct != (label == "correct")
                solutions.append({"solution_id": f"{t}#{sol['id']}", "task_id": t, "program": program,
                                  "is_correct": is_correct, "pass_frac": q["passed"] / q["total"]})

    # the program the labeller checks expectations with: the task's first correct solution
    reference: Dict[str, str] = {}
    for s in solutions:
        if s["is_correct"]:
            reference.setdefault(s["task_id"], s["program"])

    # at most 8 correct and 24 buggy solutions per task, in id order
    capped, seen = [], collections.Counter()
    for s in sorted(solutions, key=lambda s: (s["task_id"], s["solution_id"])):
        k = (s["task_id"], s["is_correct"])
        if seen[k] < (MAX_CORRECT if s["is_correct"] else MAX_BUGGY):
            seen[k] += 1
            capped.append(s)
    counts["over_cap"] = len(solutions) - len(capped)

    task_ids = sorted(t for t in tasks if t in kept)
    shuffled = list(task_ids)
    random.Random(SEED).shuffle(shuffled)
    n_eval = int(round(EVAL_FRACTION * len(shuffled)))
    split = {t: ("eval" if i < n_eval else "train") for i, t in enumerate(shuffled)}

    by_task = collections.defaultdict(list)
    for s in capped:
        by_task[s["task_id"]].append(s)
    pairs = []
    for t in sorted(by_task):
        group = sorted(by_task[t], key=lambda s: s["solution_id"])
        _, buggy_pairs = disjoint_pairs(group, random.Random(f"{SEED}:{t}:disjoint"))
        for a, b in buggy_pairs:
            suffix = lambda s: s["solution_id"].split("#", 1)[1]  # noqa: E731
            if random.Random(f"{SEED}:{t}#{suffix(a)}|{suffix(b)}").random() < 0.5:
                a, b = b, a
            pairs.append({"case_id": f"{t}#{suffix(a)}|{suffix(b)}", "task_id": t,
                          "solutions": [{"solution_id": s["solution_id"], "program": s["program"],
                                         "pass_frac": s["pass_frac"]} for s in (a, b)]})

    write_jsonl(TASKS, [{"task_id": t, "split": split[t], "entry_point": tasks[t]["entry_point"],
                         "description": description(tasks[t]),
                         "reference_program": reference.get(t) or normalize_program(canonical_source(tasks[t]))}
                        for t in task_ids])
    write_jsonl(PAIRS, pairs)
    n_split = collections.Counter(split[p["task_id"]] for p in pairs)
    print(f"{len(capped)} solutions ({sum(s['is_correct'] for s in capped)} correct) on {len(by_task)} tasks "
          f"({dict(counts)}); {n_eval} eval and {len(task_ids) - n_eval} train tasks; "
          f"{len(pairs)} buggy-vs-buggy pairs ({dict(n_split)}); wrote {TASKS.relative_to(DATA.parent)} "
          f"and {PAIRS.relative_to(DATA.parent)}")


if __name__ == "__main__":
    main()
