"""Step 3 of the dataset: group each task's tests by how the sample programs fare on them,
and keep one test per group.

    python scripts/data/dedupe_tests.py [--out data/evalplus/test_groups.jsonl]

Two tests of a task are in one group when every scored sample program (the records of
data/evalplus/scores_all.jsonl.gz without a load error; the canonical solutions' left
out) passes both or fails both. A test a program's run did not count (timed out on, or
not reached within the time budget) is a third outcome in that program's slot, so two
tests share a group only when their outcome is the same in every program. Of each group
the test whose assertion (`assert f(args) == expected`) is shortest is kept, the
alphabetically first of those on a tie.

One record per task:
    {"task_id", "n_tests", "n_scored", "n_programs", "n_groups",
     "groups": [{"kept": i, "members": [i, ...], "n_pass", "n_fail", "n_unknown", "size": chars}, ...],
     "kept": [i, ...] (sorted), "beyond_scored": n}
The tests and the programs' outcomes on them need the canonical solutions' outputs,
which this computes the first time (evalplus.hidden_tests; Linux or macOS).
"""

import argparse
import ast
import collections
import gzip
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drp_coding.evalplus import EVALPLUS, hidden_tests, load_module, load_tasks, unlimited_int_digits  # noqa: E402

MAX_TESTS = 2000  # the tests the scores cover
UNKNOWN, PASS, FAIL = "?", "P", "F"


def assertion_texts(entry_point: str, module: str) -> List[str]:
    """Every test of the module as an assertion, in suite order ("" where it does not parse)."""
    inputs, results = load_module(module)
    out = []
    with unlimited_int_digits():
        for inp, res in zip(inputs, results):
            src = f"assert {entry_point}({', '.join(repr(a) for a in inp)}) == {res!r}"
            try:
                out.append(ast.unparse(ast.parse(src).body[0]))
            except (SyntaxError, ValueError):
                out.append("")
    return out


def program_records(scores_path: Path) -> Dict[str, List[dict]]:
    """The sample programs' score records per task (the last record of each solution id),
    without the canonical solutions and the programs that did not load."""
    latest: Dict[str, dict] = {}
    with gzip.open(scores_path, "rt", encoding="utf-8") as f:
        for rec in map(json.loads, f):
            if rec["solution_id"].endswith("#canonical") or rec.get("load_error"):
                continue
            latest[rec["solution_id"]] = rec
    by_task: Dict[str, List[dict]] = collections.defaultdict(list)
    for sid, rec in latest.items():
        by_task[sid.rsplit("#", 1)[0]].append(rec)
    return by_task


def status_vectors(records: List[dict], n_scored: int) -> List[Tuple[str, ...]]:
    """Per test (0 .. n_scored - 1), its outcome in every program."""
    vectors = [[UNKNOWN] * len(records) for _ in range(n_scored)]
    for j, rec in enumerate(records):
        excluded = set(rec.get("timed_out", []))
        failed = set(rec.get("failed", []))
        reached = rec["total"] + len(excluded)  # the indices the run reached, in suite order
        for i in range(min(n_scored, reached)):
            if i not in excluded:
                vectors[i][j] = FAIL if i in failed else PASS
    return [tuple(v) for v in vectors]


def group_tests(records: List[dict], n_scored: int, sizes: List[int], texts: List[str]) -> List[dict]:
    """The groups of identical outcome vectors, each with the test kept of it."""
    members: Dict[Tuple[str, ...], List[int]] = {}
    for i, v in enumerate(status_vectors(records, n_scored)):
        members.setdefault(v, []).append(i)
    groups = []
    for v, idx in members.items():
        kept = min(idx, key=lambda i: (sizes[i], texts[i], i))
        groups.append({"kept": kept, "members": idx, "n_pass": v.count(PASS), "n_fail": v.count(FAIL),
                       "n_unknown": v.count(UNKNOWN), "size": sizes[kept]})
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=EVALPLUS / "scores_all.jsonl.gz")
    ap.add_argument("--out", type=Path, default=EVALPLUS / "test_groups.jsonl")
    args = ap.parse_args()

    tasks = load_tasks()
    hidden = hidden_tests(tasks)
    by_task = program_records(args.scores)
    out = []
    for t in sorted(by_task):
        if t not in tasks:
            continue
        records = by_task[t]
        n_reached = max(r["total"] + len(r.get("timed_out", [])) for r in records)
        texts = assertion_texts(tasks[t]["entry_point"], hidden[t]["module"])
        sizes = [len(x) if x else 10 ** 9 for x in texts]
        n_scored = min(len(texts), MAX_TESTS, n_reached)
        groups = group_tests(records, n_scored, sizes, texts)
        out.append({"task_id": t, "n_tests": len(texts), "n_scored": n_scored, "n_programs": len(records),
                    "n_groups": len(groups), "groups": groups, "kept": sorted(g["kept"] for g in groups),
                    "beyond_scored": len(texts) - n_scored})
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for rec in out:
            f.write(json.dumps(rec) + "\n")
    n_scored, n_kept = sum(r["n_scored"] for r in out), sum(r["n_groups"] for r in out)
    print(f"{len(out)} tasks: {n_scored} tests -> {n_kept} kept ({n_kept / n_scored:.1%}); wrote {args.out}")


if __name__ == "__main__":
    main()
