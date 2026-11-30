"""Step 4 of the dataset: select each task's solutions from the samples of four Code Llama
runs.

    python scripts/data/select_samples.py [--out data/evalplus/solutions.jsonl]

The candidates are the samples at temperature 0.8 of code-llama-7b, -13b, -34b and
phind-code-llama-34b-v2 (data/evalplus/samples/, download_evalplus.py), normalized and
deduped as when they were scored (evalplus.gather_samples), with a score record
(scores_all.jsonl.gz, found by the program's hash) and no load error. Each is read over
the task's kept tests only (test_groups.jsonl): a kept test counts when the program's run
reached it and did not time out on it. Per task:

- correct: passes every counted kept test; up to 8, drawn at random;
- incorrect: fails some counted kept test, passes at least half of them, and does not
  pass (fails, times out on, or does not reach) a kept test whose assertion is at most
  300 characters long, so a counterexample can be quoted; up to 24, chosen to cover as
  many distinct failure signatures (the set of kept tests not passed) as possible, then
  filled at random.

The draws are seeded per task. One record per task, its solutions in their drawn order:
    {"task_id", "humaneval_id", "entry_point", "n_candidates", "n_kept_tests",
     "correct": [{"id", "model", "temp", "sample", "passed", "total", "program"}, ...],
     "incorrect": [{..., "n_failed", "short_counterexamples"}, ...]}
"""

import argparse
import collections
import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drp_coding.evalplus import (  # noqa: E402
    EVALPLUS, canonical_source, gather_samples, load_tasks, normalize_program, program_hash, sample_zips,
)

MODELS = ("code-llama-7b", "code-llama-13b", "code-llama-34b", "phind-code-llama-34b-v2")
TEMPERATURE = 0.8
MAX_CORRECT = 8
MAX_INCORRECT = 24
MIN_INCORRECT_PASS = 0.5  # of the counted kept tests
MAX_COUNTEREXAMPLE_CHARS = 300
SEED = 0


def load_scores(path: Path) -> dict:
    """The sample programs' score records by '<task_id>|<program hash>' (read off the key)."""
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for rec in map(json.loads, f):
            sid, h = rec["key"].split("|", 2)[:2]
            if not sid.endswith("#canonical"):
                out[f"{sid.rsplit('#', 1)[0]}|{h}"] = rec
    return out


def kept_status(rec: dict, kept) -> dict:
    """A program's results on the kept tests: counted (reached, not timed out), passed, and
    not passed (failed, timed out, or not reached)."""
    excluded = set(rec.get("timed_out", []))
    failed = set(rec.get("failed", []))
    reached = rec["total"] + len(excluded)
    counted = [i for i in kept if i < reached and i not in excluded]
    passed = [i for i in counted if i not in failed]
    not_passed = [i for i in kept if i >= reached or i in excluded or i in failed]
    return {"counted": counted, "passed": passed, "not_passed": not_passed}


def select_task(candidates, kept, sizes, rng: random.Random, reasons: collections.Counter):
    """(correct, incorrect): the kept (candidate, status) pairs of one task."""
    correct, incorrect = [], []
    for c, rec in candidates:
        st = kept_status(rec, kept)
        if not st["counted"]:
            reasons["no_counted_tests"] += 1
        elif len(st["passed"]) == len(st["counted"]):
            correct.append((c, st))
        elif len(st["passed"]) / len(st["counted"]) < MIN_INCORRECT_PASS:
            reasons["incorrect_low_pass_rate"] += 1
        elif not any(sizes.get(i, 10 ** 9) <= MAX_COUNTEREXAMPLE_CHARS for i in st["not_passed"]):
            reasons["incorrect_no_short_counterexample"] += 1
        else:
            incorrect.append((c, st))
    rng.shuffle(correct)
    rng.shuffle(incorrect)
    correct = correct[:MAX_CORRECT]
    if len(incorrect) > MAX_INCORRECT:
        # distinct failure signatures first, then the rest in the shuffled order
        seen, first, rest = set(), [], []
        for c, st in incorrect:
            sig = frozenset(st["not_passed"])
            (rest if sig in seen else first).append((c, st))
            seen.add(sig)
        incorrect = (first + rest)[:MAX_INCORRECT]
    return correct, incorrect


def entry(c: dict, st: dict, sizes: dict, incorrect: bool) -> dict:
    d = {"id": c["id"], "model": c["model"], "temp": c["temp"], "sample": c["sample"],
         "passed": len(st["passed"]), "total": len(st["counted"]), "program": c["program"]}
    if incorrect:
        d["n_failed"] = len(st["not_passed"])
        d["short_counterexamples"] = sum(sizes.get(i, 10 ** 9) <= MAX_COUNTEREXAMPLE_CHARS for i in st["not_passed"])
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=EVALPLUS / "scores_all.jsonl.gz")
    ap.add_argument("--groups", type=Path, default=EVALPLUS / "test_groups.jsonl")
    ap.add_argument("--out", type=Path, default=EVALPLUS / "solutions.jsonl")
    args = ap.parse_args()
    if sys.version_info[:2] == (3, 12):
        print("note: the shipped scores and solutions were made under a Python other than 3.12, which writes five "
              "programs' f-strings in another form (README: The dataset)", file=sys.stderr)

    tasks = load_tasks()
    canonical = {t: normalize_program(canonical_source(row)) for t, row in tasks.items()}
    with args.groups.open(encoding="utf-8") as f:
        groups = {rec["task_id"]: rec for rec in map(json.loads, f)}
    zips = sample_zips(MODELS, (TEMPERATURE,))
    if len(zips) < len(MODELS):
        sys.exit("the sample zips are missing: run scripts/data/download_evalplus.py")
    counts = collections.Counter()
    candidates = gather_samples(zips, tasks, canonical, counts)
    scores = load_scores(args.scores)
    by_task = collections.defaultdict(list)
    for c in candidates:
        rec = scores.get(f"{c['task_id']}|{program_hash(c['program'])}")
        if rec is None:
            counts["unscored"] += 1
        elif rec.get("load_error"):
            counts["load_error"] += 1
        else:
            by_task[c["task_id"]].append((c, rec))

    records, reasons = [], collections.Counter()
    for t in sorted(tasks):
        if t not in groups or t not in by_task:
            continue
        kept = list(groups[t]["kept"])
        sizes = {g["kept"]: g.get("size", 10 ** 9) for g in groups[t]["groups"]}
        correct, incorrect = select_task(by_task[t], kept, sizes, random.Random(f"{SEED}:{t}"), reasons)
        records.append({"task_id": t, "humaneval_id": int(t.rsplit("_", 1)[1]), "entry_point": tasks[t]["entry_point"],
                        "n_candidates": len(by_task[t]), "n_kept_tests": len(kept),
                        "correct": [entry(c, st, sizes, False) for c, st in correct],
                        "incorrect": [entry(c, st, sizes, True) for c, st in incorrect]})
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    n_correct = sum(len(r["correct"]) for r in records)
    n_incorrect = sum(len(r["incorrect"]) for r in records)
    print(f"{counts['samples']} samples ({dict(counts)}); wrote {args.out}: {len(records)} tasks, "
          f"{n_correct} correct and {n_incorrect} incorrect solutions; left out: {dict(reasons)}")


if __name__ == "__main__":
    main()
