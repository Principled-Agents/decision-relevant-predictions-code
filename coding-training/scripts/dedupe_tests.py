#!/usr/bin/env python
"""Group a task's hidden tests by their behaviour across the sample programs
and keep one test per group.

    python scripts/dedupe_tests.py

Two hidden tests of a task are in the same group when every scored program
(the candidates of scripts/score_evalplus.py, i.e. every normalized, deduped
sample) passes both or fails both: their pass/fail vectors over the programs
are identical. A test a program did not count (timed out on, or not reached
within the time budget; the score record's `timed_out`) is a third value in
that program's slot, so two tests are grouped only when their status is the
same in every program.
Of each group the test with the fewest characters in its assertion form
(`assert f(args) == expected`) is kept, the alphabetically first on a tie.

The score cache is the `--score-cache` of scripts/score_evalplus.py (one
record per program: `failed` and `timed_out` indices into the task's hidden
tests, `total` counted); the canonical solution's records are left out, as
the groups are meant to reflect the generations. Only the first
`data.quality_max_tests` tests are scored, so only those are grouped; the
rest of the suite is reported as `beyond_scored`.

Output, one record per task:
    {"task_id", "n_tests", "n_scored", "n_programs", "n_groups",
     "groups": [{"kept": i, "members": [i, ...], "size": chars}, ...],
     "kept": [i, ...] (sorted), "beyond_scored": n}
and a summary on stdout.
"""

import argparse
import ast
import collections
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.evalplus import unlimited_int_str  # noqa: E402
from src.utils import read_jsonl  # noqa: E402

UNKNOWN, PASS, FAIL = "?", "P", "F"


def assertion_texts(entry_point: str, module: str) -> List[str]:
    """Every hidden test of the module as an assertion, in suite order (""
    where the assertion does not parse)."""
    ns: dict = {}
    with unlimited_int_str():
        exec(module, ns)  # noqa: S102 - dataset test data
        out = []
        for inp, res in zip(ns["inputs"], ns["results"]):
            src = f"assert {entry_point}({', '.join(repr(a) for a in inp)}) == {res!r}"
            try:
                out.append(ast.unparse(ast.parse(src).body[0]))
            except (SyntaxError, ValueError):
                out.append("")
    return out


def program_records(cache_path: Path) -> Dict[str, List[dict]]:
    """The score records per task, the latest per solution id (the canonical
    solutions' left out)."""
    latest: Dict[str, dict] = {}
    for rec in read_jsonl(cache_path):
        sid = rec["solution_id"]
        if sid.endswith("#canonical"):
            continue
        if rec.get("load_error"):
            continue
        latest[sid] = rec
    by_task: Dict[str, List[dict]] = collections.defaultdict(list)
    for sid, rec in latest.items():
        by_task[sid.rsplit("#", 1)[0]].append(rec)
    return by_task


def status_vectors(records: List[dict], n_scored: int) -> List[Tuple[str, ...]]:
    """Per test index (0..n_scored-1), its status in every program."""
    vectors = [[UNKNOWN] * len(records) for _ in range(n_scored)]
    for j, rec in enumerate(records):
        excluded = set(rec.get("timed_out", []))
        failed = set(rec.get("failed", []))
        counted = rec["total"] + len(excluded)  # the indices the run reached, in suite order
        for i in range(min(n_scored, counted)):
            if i in excluded:
                continue
            vectors[i][j] = FAIL if i in failed else PASS
    return [tuple(v) for v in vectors]


def group_tests(records: List[dict], n_scored: int, sizes: List[int], texts: List[str]) -> List[dict]:
    """The groups of identical status vectors, each with the kept test:
    fewest characters (`sizes`), then alphabetical (`texts`), then index."""
    vectors = status_vectors(records, n_scored)
    members: Dict[Tuple[str, ...], List[int]] = collections.OrderedDict()
    for i, v in enumerate(vectors):
        members.setdefault(v, []).append(i)
    groups = []
    for v, idx in members.items():
        kept = min(idx, key=lambda i: (sizes[i], texts[i], i))
        g = {"kept": kept, "members": idx, "n_pass": v.count(PASS), "n_fail": v.count(FAIL), "n_unknown": v.count(UNKNOWN)}
        g["size"] = sizes[kept]
        groups.append(g)
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None, help="YAML config (default: the defaults of src/config.py)")
    ap.add_argument("--set", action="append", default=[], help="dot.path=value config override")
    ap.add_argument("--score-cache", default="data/scores_he_all.jsonl.gz",
                    help="the score cache of scripts/score_evalplus.py (every candidate's per-test results)")
    ap.add_argument("--out", default="data/evalplus_test_groups.jsonl")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    by_task = program_records(resolve_path(args.score_cache))
    if not by_task:
        sys.exit(f"no score records in {args.score_cache}")

    cfg.data.evalplus_files = []  # tasks only
    cfg.data.evalplus_test_groups = ""  # the whole hidden suite, which the cache was scored on
    tasks = load_dataset(cfg.data).tasks

    records_out = []
    stats = collections.Counter()
    ratios = []
    group_sizes = []
    for task_id in sorted(by_task):
        records = by_task[task_id]
        n_reached = max(r["total"] + len(r.get("timed_out", [])) for r in records)
        task = tasks.get(task_id)
        if task is None:
            stats["task_not_in_dataset"] += 1
            continue
        texts = assertion_texts(task.entry_point, task.hidden.code)
        n_tests = len(texts)
        sizes = [len(t) if t else 10 ** 9 for t in texts]
        n_scored = min(n_tests, cfg.data.quality_max_tests, n_reached)
        groups = group_tests(records, n_scored, sizes, texts)
        kept = sorted(g["kept"] for g in groups)
        records_out.append({
            "task_id": task_id, "n_tests": n_tests, "n_scored": n_scored, "n_programs": len(records),
            "n_groups": len(groups), "groups": groups, "kept": kept, "beyond_scored": n_tests - n_scored,
        })
        stats["tasks"] += 1
        stats["tests_scored"] += n_scored
        stats["tests_kept"] += len(groups)
        stats["programs"] += len(records)
        ratios.append(len(groups) / n_scored if n_scored else 1.0)
        group_sizes.extend(len(g["members"]) for g in groups)
        stats["singleton_groups"] += sum(1 for g in groups if len(g["members"]) == 1)
        stats["all_pass_groups"] += sum(1 for g in groups if g["n_fail"] == 0 and g["n_unknown"] == 0)

    print(f"{stats['tasks']} tasks, {stats['programs']} programs: {stats['tests_scored']} scored tests -> "
          f"{stats['tests_kept']} kept ({stats['tests_kept'] / max(1, stats['tests_scored']):.1%})")
    print(f"kept fraction per task: median {statistics.median(ratios):.2f}, "
          f"min {min(ratios):.2f}, max {max(ratios):.2f}")
    print(f"groups: {stats['singleton_groups']} singletons, {stats['all_pass_groups']} groups every program passes; "
          f"largest group {max(group_sizes)} tests")
    dist = collections.Counter(min(len(r["kept"]), 200) // 20 * 20 for r in records_out)
    print("tasks by tests kept (bins of 20):", " ".join(f"{k}-{k + 19}:{v}" for k, v in sorted(dist.items())))
    out = resolve_path(args.out)
    with open(out, "w") as f:
        for rec in records_out:
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
