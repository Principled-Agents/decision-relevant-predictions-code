#!/usr/bin/env python
"""Select the EvalPlus HumanEval+ samples the games are played on, from the
all-tests score cache and the test groups: data/evalplus_he.jsonl, and the
second draw the judges are distilled on, data/evalplus_he_judge.jsonl.

    python scripts/select_evalplus.py --out first_draw.jsonl
    python scripts/select_evalplus.py --seed 1 --exclude first_draw.jsonl --out data/evalplus_he_judge.jsonl
    python scripts/select_evalplus.py --min-counted-frac 1.0 --exclude data/evalplus_he_judge.jsonl

(The judges' draw takes none of a first draw's programs, and the agents'
extract was then drawn again without the judges' programs, from the
candidates scored on every kept test: the two files share no program.)

The sample programs are those of the four Code Llama runs at temperature
0.8 (Code Llama 7B, 13B and 34B and Phind-CodeLlama-34B-v2), read from the
release zips (normalized, deduped). Their scores come from the cache
scripts/score_evalplus.py wrote for every unique program on the task's
whole hidden suite, looked up by the program's hash, and are read over the
*kept* tests only (the `kept` indices of scripts/dedupe_tests.py's groups
file: one test per group of tests that pass or fail together on every
program). Per task:

- candidates: the samples of those runs with a score record and no load
  error;
- correct: passes every counted kept test (reached and not timed out; the
  rule quality.ensure_quality relabels with, so the labels survive the
  load); up to 8, drawn at random (seeded);
- incorrect: fails some counted kept test, passes at least half of the
  counted kept ones, and fails (or timed out on, or did not reach) a kept
  test whose assertion is at most 300 characters long, so the agent can
  quote a counterexample; up to 24, chosen to cover as many distinct failure
  signatures (the set of kept tests not passed) as possible, in a seeded
  random order, then filled at random.

One record per task, which data.load_dataset reads:

    {"task_id", "humaneval_id", "entry_point", "n_candidates", "n_kept_tests",
     "correct": [{"id", "model", "temp", "sample", "passed", "total", "program"}, ...],
     "incorrect": [{..., "n_failed", "short_counterexamples"}, ...]}

(`passed` / `total` over the counted kept tests). The summary reports the
tasks short of the caps and the pairs the disjoint pairing
(data.disjoint_pairs) makes of them.
"""

import argparse
import collections
import glob
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.data import normalize_program  # noqa: E402
from src.evalplus import (  # noqa: E402
    DEFAULT_SAMPLES_DIR, SPECIAL_ORACLE_TASKS, dedupe, he_task_id, load_humaneval_plus, parse_asset_name,
)
from src.utils import read_jsonl, setup_logging  # noqa: E402

MODELS = ("code-llama-7b", "code-llama-13b", "code-llama-34b", "phind-code-llama-34b-v2")
TEMP = 0.8
MAX_CORRECT = 8
MAX_INCORRECT = 24
MIN_INCORRECT_PASS = 0.5  # of the counted kept tests
MAX_COUNTEREXAMPLE_CHARS = 300


def _extract_module():
    spec = importlib.util.spec_from_file_location("score_evalplus", Path(__file__).with_name("score_evalplus.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def program_hash(program: str) -> str:
    return hashlib.sha1(program.encode()).hexdigest()[:12]


def load_scores(cache_path: Path) -> Dict[str, dict]:
    """Score records by (task_id, program hash), the hash read off the cache
    key (`<solution_id>|<hash>|...`), so a program scores the same whichever
    run it is attributed to after deduping."""
    out = {}
    for rec in read_jsonl(cache_path):
        sid, h = rec["key"].split("|", 2)[:2]
        if sid.endswith("#canonical"):
            continue
        out[f"{sid.rsplit('#', 1)[0]}|{h}"] = rec
    return out


def kept_status(rec: dict, kept: Sequence[int]) -> dict:
    """A program's results over the kept tests: counted (reached, not timed
    out), passed, and not_passed (failed, timed out, or unreached)."""
    excluded = set(rec.get("timed_out", []))
    failed = set(rec.get("failed", []))
    reached = rec["total"] + len(excluded)
    counted = [i for i in kept if i < reached and i not in excluded]
    passed = [i for i in counted if i not in failed]
    not_passed = [i for i in kept if i >= reached or i in excluded or i in failed]
    return {"counted": counted, "passed": passed, "not_passed": not_passed}


def select_task(cands: list, kept: List[int], sizes: Dict[int, int], min_counted_frac: float, rng: random.Random):
    """(correct, incorrect, reasons): each entry (candidate, status)."""
    reasons = collections.Counter()
    correct, incorrect = [], []
    for c, rec in cands:
        st = kept_status(rec, kept)
        if not st["counted"]:
            reasons["no_counted_tests"] += 1
            continue
        if len(st["counted"]) < min_counted_frac * len(kept):
            # the scorer's time budget cut the run short, or tests timed out: too little is known of it
            reasons["incomplete_scores"] += 1
            continue
        if len(st["passed"]) == len(st["counted"]):  # as Dataset.relabel_by_tests: every counted test passed
            correct.append((c, st))
            continue
        if len(st["passed"]) / len(st["counted"]) < MIN_INCORRECT_PASS:
            reasons["incorrect_low_pass_rate"] += 1
        elif not any(sizes.get(i, 10 ** 9) <= MAX_COUNTEREXAMPLE_CHARS for i in st["not_passed"]):
            reasons["incorrect_no_short_counterexample"] += 1
        else:
            incorrect.append((c, st))
    reasons["correct_available"] += len(correct)
    reasons["incorrect_available"] += len(incorrect)
    rng.shuffle(correct)
    rng.shuffle(incorrect)
    if len(correct) > MAX_CORRECT:
        reasons["correct_over_cap"] += len(correct) - MAX_CORRECT
        correct = correct[:MAX_CORRECT]
    if len(incorrect) > MAX_INCORRECT:
        # distinct failure signatures first, then the rest in the shuffled order
        seen, first, rest = set(), [], []
        for c, st in incorrect:
            sig = frozenset(st["not_passed"])
            (rest if sig in seen else first).append((c, st))
            seen.add(sig)
        reasons["incorrect_over_cap"] += len(incorrect) - MAX_INCORRECT
        reasons["incorrect_signatures"] += len(seen)
        incorrect = (first + rest)[:MAX_INCORRECT]
    return correct, incorrect, reasons


def disjoint_counts(n_correct: int, n_incorrect: int, per_type: int):
    """Pairs per type the disjoint pairing makes (data.disjoint_pairs)."""
    n = min(n_correct, n_incorrect // 3, per_type)
    if n:
        return n, n
    if n_correct and n_incorrect:
        return 1, 0
    if not n_correct:
        return 0, min(n_incorrect // 2, per_type)
    return 0, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None, help="YAML config (default: the defaults of src/config.py)")
    ap.add_argument("--set", action="append", default=[], help="dot.path=value config override")
    ap.add_argument("--score-cache", default="data/scores_he_all.jsonl.gz",
                    help="the all-tests score cache of scripts/score_evalplus.py")
    ap.add_argument("--groups", default="data/evalplus_test_groups.jsonl", help="scripts/dedupe_tests.py's records")
    ap.add_argument("--samples-dir", default=DEFAULT_SAMPLES_DIR)
    ap.add_argument("--min-counted-frac", type=float, default=0.0,
                    help="drop candidates counted on fewer than this fraction of the kept tests (timed out or not "
                         "reached within the scorer's 60 s budget); 1.0: only candidates run on every kept test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/evalplus_he.jsonl")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="extract files whose programs are left out (a held-out draw: the judge's training data)")
    args = ap.parse_args()

    setup_logging()
    cfg = load_config(args.config, args.set)
    rows = load_humaneval_plus(resolve_path(cfg.data.evalplus_dataset))
    tasks, canonical = {}, {}
    for row in rows:
        if row["task_id"] in SPECIAL_ORACLE_TASKS:
            continue
        task_id = he_task_id(int(row["task_id"].rsplit("/", 1)[1]))
        tasks[task_id] = SimpleNamespace(task_id=task_id, entry_point=row["entry_point"],
                                         humaneval_id=int(row["task_id"].rsplit("/", 1)[1]))
        canonical[task_id] = normalize_program(row["prompt"] + row["canonical_solution"])
    groups = {rec["task_id"]: rec for rec in read_jsonl(resolve_path(args.groups))}

    samples_dir = resolve_path(args.samples_dir)
    zips = []
    for p in sorted(glob.glob(str(samples_dir / "*.zip"))):
        parsed = parse_asset_name(Path(p).name)
        if parsed and parsed[1] == TEMP and parsed[0] in MODELS:
            zips.append(Path(p))
    if not zips:
        sys.exit(f"no zips in {samples_dir} of temperature {TEMP} and models {MODELS}")
    counts = collections.Counter()
    extract = _extract_module()
    print(f"reading {len(zips)} zip files...", flush=True)
    candidates = extract.gather_candidates(zips, SimpleNamespace(tasks=tasks), cfg, counts)
    candidates, counts["duplicates"] = dedupe(candidates, canonical)
    scores = load_scores(resolve_path(args.score_cache))
    excluded = set()
    for f in args.exclude:
        for rec in read_jsonl(resolve_path(f)):
            for label in ("correct", "incorrect"):
                excluded.update(f"{rec['task_id']}|{program_hash(sol['program'])}" for sol in rec.get(label, []))
    by_task = collections.defaultdict(list)
    for c in candidates:
        if f"{c.task_id}|{program_hash(c.program)}" in excluded:
            counts["excluded"] += 1
            continue
        rec = scores.get(f"{c.task_id}|{program_hash(c.program)}")
        if rec is None:
            counts["unscored"] += 1
        elif rec.get("load_error"):
            counts["load_error"] += 1
        else:
            by_task[c.task_id].append((c, rec))
    print(f"{counts['samples']} samples -> {sum(len(v) for v in by_task.values())} scored unique candidates on "
          f"{len(by_task)} tasks ({dict(counts)})", flush=True)

    records, reasons = [], collections.Counter()
    short, pairs = [], collections.Counter()
    pairs_per_type = cfg.data.pairs_per_type
    for task_id in sorted(tasks):
        g = groups.get(task_id)
        if g is None or task_id not in by_task:
            reasons["task_without_groups_or_candidates"] += 1
            continue
        kept = list(g["kept"])
        sizes = {grp["kept"]: grp.get("size", 10 ** 9) for grp in g["groups"]}
        rng = random.Random(f"{args.seed}:{task_id}")
        correct, incorrect, why = select_task(by_task[task_id], kept, sizes, args.min_counted_frac, rng)
        reasons.update(why)

        def entry(c, st, label):
            d = {"id": c.suffix, "model": c.model, "temp": c.temp, "sample": c.sample,
                 "passed": len(st["passed"]), "total": len(st["counted"]), "program": c.program}
            if label == "incorrect":
                d["n_failed"] = len(st["not_passed"])
                d["short_counterexamples"] = sum(1 for i in st["not_passed"]
                                                 if sizes.get(i, 10 ** 9) <= MAX_COUNTEREXAMPLE_CHARS)
            return d

        records.append({
            "task_id": task_id, "humaneval_id": tasks[task_id].humaneval_id, "entry_point": tasks[task_id].entry_point,
            "n_candidates": len(by_task[task_id]), "n_kept_tests": len(kept),
            "correct": [entry(c, st, "correct") for c, st in correct],
            "incorrect": [entry(c, st, "incorrect") for c, st in incorrect],
        })
        if len(correct) < MAX_CORRECT or len(incorrect) < MAX_INCORRECT:
            short.append(f"{task_id.rsplit('_', 1)[1]}:{len(correct)}/{len(incorrect)}")
        x, y = disjoint_counts(len(correct), len(incorrect), pairs_per_type)
        pairs["correct_vs_buggy"] += x
        pairs["buggy_vs_buggy"] += y
        pairs["full_tasks"] += x == pairs_per_type and y == pairs_per_type

    out_path = resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    n_correct = sum(len(r["correct"]) for r in records)
    n_incorrect = sum(len(r["incorrect"]) for r in records)
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB): {len(records)} tasks, "
          f"{n_correct} correct / {n_incorrect} incorrect solutions", flush=True)
    print("selection:", dict(reasons), flush=True)
    print(f"tasks short of {MAX_CORRECT}/{MAX_INCORRECT} (correct/incorrect): {len(short)}: {' '.join(short)}")
    print(f"disjoint pairs at {pairs_per_type} per type: {dict(pairs)} "
          f"(tasks with the full {pairs_per_type} + {pairs_per_type}: {pairs['full_tasks']})", flush=True)
    models = collections.Counter((s["model"], label) for r in records for label in ("correct", "incorrect") for s in r[label])
    print("by model:", {f"{m} {label}": n for (m, label), n in sorted(models.items())}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
