"""Step 2 of the dataset: run every sample program on its task's whole test suite.

    python scripts/data/score_samples.py [--shard I/N] [--out data/evalplus/scores_all.jsonl.gz]

Reads every zip in data/evalplus/samples/ (download_evalplus.py), in name order;
normalizes each sample (evalplus.usable: it must parse, stay within 4000 characters and
define the entry point) and keeps the first occurrence of each normalized program of a
task, leaving out copies of the task's canonical solution (evalplus.gather_samples). A
sample is known by its `<task_id>#<model>-t<temperature>-<k>` id, after the run that
first holds it.

Every program then runs on the task's test suite in the sandbox (Linux or macOS): 2 s per
test, at most 2000 tests and 60 s in all. The canonical solution runs first; the tests it
times out on are skipped for every program of the task. One record per program:

    {"key": "<solution_id>|<program hash>|2000|2.0|60.0|tests:<suite hash>:<atol>",
     "solution_id", "passed", "total" (the counted tests: reached and not timed out),
     "timed_out" (the indices not counted), "failed" (the counted ones not passed),
     "load_error"}

The shipped data/evalplus/scores_all.jsonl.gz holds the 168,464 records this step wrote,
the canonical solutions' included; the grouping of the tests, the selection of the
samples and the pass rates of the pairs are all read off it. Rerunning it takes about a
day of CPU time; records already in --out are kept, and --shard splits the programs over
machines (concatenate the outputs).
"""

import argparse
import collections
import gzip
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drp_coding.evalplus import (  # noqa: E402
    EVALPLUS, canonical_source, gather_samples, hidden_tests, load_tasks, normalize_program, program_hash, sample_zips,
    usable,
)
from drp_coding.sandbox import QualityResult, Sandbox  # noqa: E402

MAX_TESTS = 2000
TIMEOUT_S = 2.0
TIME_BUDGET_S = 60.0


def record_key(solution_id: str, program: str, module: str, atol: float) -> str:
    return (f"{solution_id}|{program_hash(program)}|{MAX_TESTS}|{TIMEOUT_S}|{TIME_BUDGET_S}"
            f"|tests:{hashlib.sha1(module.encode()).hexdigest()[:12]}:{atol:g}")


def record(key: str, solution_id: str, r: QualityResult) -> dict:
    return {"key": key, "solution_id": solution_id, "passed": r.passed, "total": r.total,
            "timed_out": list(r.excluded), "failed": list(r.failed), "load_error": r.load_error}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=EVALPLUS / "scores_all.jsonl.gz")
    ap.add_argument("--shard", default=None, metavar="I/N", help="score only every N-th sample program, from the I-th")
    args = ap.parse_args()

    tasks = load_tasks()
    canonical = {t: normalize_program(canonical_source(row)) for t, row in tasks.items()}
    tasks = {t: row for t, row in tasks.items() if canonical[t] is not None}
    hidden = hidden_tests(tasks)
    atol = {t: float(row.get("atol") or 0.0) for t, row in tasks.items()}
    zips = sample_zips()
    if not zips:
        sys.exit("no sample zips in data/evalplus/samples: run scripts/data/download_evalplus.py")
    counts = collections.Counter()
    samples = gather_samples(zips, tasks, canonical, counts)
    print(f"{len(zips)} zips: {counts['samples']} samples -> {len(samples)} unique programs ({dict(counts)})", flush=True)
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        samples = samples[i::n]

    done = {}
    if args.out.exists():
        with gzip.open(args.out, "rt", encoding="utf-8") as f:
            done = {rec["key"]: rec for rec in map(json.loads, f)}
    sandbox = Sandbox(timeout_s=TIMEOUT_S)

    def score(program: str, t: str, skip=()) -> QualityResult:
        return sandbox.run_quality(program, hidden[t]["module"], tasks[t]["entry_point"], atol[t], MAX_TESTS, skip,
                                   TIME_BUDGET_S)

    with gzip.open(args.out, "at", encoding="utf-8") as out:
        # the canonical solutions first: what they time out on (or do not reach) is skipped for the task
        skip = {}
        for t, row in tasks.items():
            program, _ = usable(canonical_source(row), row["entry_point"])
            if program is None:
                continue
            key = record_key(f"{t}#canonical", program, hidden[t]["module"], atol[t])
            rec = done.get(key)
            if rec is None:
                r = score(program, t)
                r = QualityResult(r.passed, r.total - len(r.timed_out), r.timed_out, r.unrun, r.load_error,
                                  tuple(i for i in r.failed if i not in r.timed_out))
                rec = record(key, f"{t}#canonical", r)
                out.write(json.dumps(rec) + "\n")
            skip[t] = tuple(rec["timed_out"])

        todo = []
        for s in samples:
            sid = f"{s['task_id']}#{s['id']}"
            key = record_key(sid, s["program"], hidden[s["task_id"]]["module"], atol[s["task_id"]])
            if key not in done:
                todo.append((key, sid, s["task_id"], s["program"]))
        print(f"{len(todo)} programs to score ({len(samples) - len(todo)} done)", flush=True)
        with ThreadPoolExecutor(max_workers=sandbox.workers) as pool:
            results = pool.map(lambda job: score(job[3], job[2], skip.get(job[2], ())), todo)
            for n, ((key, sid, _, _), r) in enumerate(zip(todo, results), 1):
                out.write(json.dumps(record(key, sid, r)) + "\n")
                if n % 1000 == 0:
                    out.flush()
                    print(f"  {n} / {len(todo)}", flush=True)


if __name__ == "__main__":
    main()
