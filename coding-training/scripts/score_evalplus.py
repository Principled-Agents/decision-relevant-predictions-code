#!/usr/bin/env python
"""Score the EvalPlus HumanEval+ samples on every hidden test of their task:
the all-tests score cache (data/scores_he_all.jsonl.gz).

    python scripts/download_evalplus_samples.py
    python scripts/download_evalplus_samples.py --temps 0.8 --models chatgpt code-llama-7b code-llama-13b \
        code-llama-34b codegen-16b codet5p-16b mistral-7b phind-code-llama-34b-v2 starcoder
    python scripts/score_evalplus.py
    gzip -c artifacts/evalplus/scores_he_all.jsonl > data/scores_he_all.jsonl.gz

Reads every `<model>_temp_<t>.zip` in --samples-dir (artifacts/evalplus/humaneval),
normalizes and dedupes the programs (see src/evalplus.py), and scores each
unique one on the task's whole hidden suite with the project's quality
scoring (src/quality.py; data.quality_* and the sandbox settings of the
config), one record per program in --score-cache:

    {"key", "solution_id", "passed", "total", "timed_out": [...], "failed": [...], "load_error"}

`failed` and `timed_out` are indices into the task's hidden tests; the
canonical solutions are scored first, and the tests they time out on are
excluded for every program of the task. Programs the cache already holds
are not scored again, so a stopped run resumes. --task-shard and
--program-shard split the work over machines; their caches are concatenated
afterwards. scripts/dedupe_tests.py and scripts/select_evalplus.py read the
cache.
"""

import argparse
import collections
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.data import Dataset, Solution, defines_entry_point, load_dataset, normalize_program  # noqa: E402
from src.evalplus import (  # noqa: E402
    DEFAULT_SAMPLES_DIR, Candidate, dedupe, he_task_id, iter_zip_samples, parse_asset_name, solution_suffix,
)
from src.quality import ensure_quality  # noqa: E402
from src.sandbox import Sandbox  # noqa: E402
from src.utils import setup_logging  # noqa: E402


def gather_candidates(zips, dataset: Dataset, cfg, counts) -> list:
    out = []
    for zip_path in zips:
        parsed = parse_asset_name(zip_path.name)
        if parsed is None:
            counts["skipped_files"] += 1
            continue
        model, temp = parsed
        n_file = 0
        for number, sample, text in iter_zip_samples(zip_path):
            counts["samples"] += 1
            task = dataset.tasks.get(he_task_id(number))
            if task is None:
                counts["unknown_task"] += 1
                continue
            program = normalize_program(text)
            if program is None:
                counts["unparsable"] += 1
                continue
            if len(program) > cfg.data.max_code_chars:
                counts["too_long"] += 1
                continue
            if not defines_entry_point(program, task.entry_point):
                counts["no_entry_point"] += 1
                continue
            out.append(Candidate(task.task_id, solution_suffix(model, temp, sample), model, temp, sample, program))
            n_file += 1
        print(f"  {zip_path.name}: {n_file} usable samples", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None, help="YAML config (default: the defaults of src/config.py)")
    ap.add_argument("--set", action="append", default=[], help="dot.path=value config override (e.g. sandbox.workers=16)")
    ap.add_argument("--samples-dir", default=DEFAULT_SAMPLES_DIR, help="project-relative or absolute")
    ap.add_argument("--score-cache", default=None, help="default: <samples-dir>/../scores_he_all.jsonl")
    ap.add_argument("--program-shard", default=None, metavar="I/N",
                    help="score only every N-th candidate of each task, offset I (after --task-shard): splits a task's "
                         "programs over machines")
    ap.add_argument("--task-shard", default=None, metavar="I/N",
                    help="score only the tasks whose index (sorted) mod N is I, to split the scoring over machines")
    ap.add_argument("--chunk", type=int, default=400, help="candidates scored per cache write")
    args = ap.parse_args()

    setup_logging()
    cfg = load_config(args.config, args.set)
    samples_dir = resolve_path(args.samples_dir)
    cfg.data.evalplus_files = []  # tasks and canonical solutions only
    cfg.data.evalplus_test_groups = ""  # the whole hidden suite (the test groups are made from these scores)
    cfg.data.quality_full_cache = ""  # scored in the sandbox
    cfg.data.quality_cache = args.score_cache or str(samples_dir.parent / "scores_he_all.jsonl")
    cfg.data.max_correct_per_task = cfg.data.max_incorrect_per_task = 0
    dataset = load_dataset(cfg.data)
    canonical = {t.task_id: t.canonical_program for t in dataset.tasks.values()}

    zips = sorted({Path(p) for p in glob.glob(str(samples_dir / "*.zip"))})
    if not zips:
        sys.exit(f"no zip files in {samples_dir} (run scripts/download_evalplus_samples.py)")
    counts = collections.Counter()
    print(f"reading {len(zips)} zip files...", flush=True)
    candidates = gather_candidates(zips, dataset, cfg, counts)
    candidates, n_dup = dedupe(candidates, canonical)
    counts["duplicates"] = n_dup
    by_task = collections.defaultdict(list)
    for c in candidates:
        by_task[c.task_id].append(c)
    if args.task_shard:
        i, n = (int(x) for x in args.task_shard.split("/"))
        by_task = {t: g for k, (t, g) in enumerate(sorted(by_task.items())) if k % n == i}
        print(f"task shard {i}/{n}: {len(by_task)} tasks", flush=True)
    if args.program_shard:
        i, n = (int(x) for x in args.program_shard.split("/"))
        by_task = {t: sorted(g, key=lambda c: c.suffix)[i::n] for t, g in by_task.items()}
        print(f"program shard {i}/{n}", flush=True)
    n_unique = sum(len(g) for g in by_task.values())
    print(f"{counts['samples']} samples -> {n_unique} unique candidates on {len(by_task)} tasks "
          f"(dropped: {dict(counts)})", flush=True)

    # score every candidate with the project's quality scoring, cached across runs (ensure_quality also relabels
    # and filters the Dataset it is given; only the records it writes to the cache are used here)
    canonical_sols = [Solution(f"{t.task_id}#canonical", t.task_id, t.canonical_program, True, "canonical")
                      for t in dataset.tasks.values()]
    sample_sols = [Solution(f"{c.task_id}#{c.suffix}", c.task_id, c.program, False, "sample")
                   for group in by_task.values() for c in group]
    t0 = time.perf_counter()
    sandbox = Sandbox(cfg.sandbox)
    # in chunks, so the score cache grows as the run goes and a stopped run keeps its work
    ensure_quality(cfg, Dataset(dataset.tasks, list(canonical_sols), sorted(dataset.tasks), []), sandbox)
    for start in range(0, len(sample_sols), args.chunk):
        chunk = Dataset(dataset.tasks, canonical_sols + sample_sols[start:start + args.chunk], sorted(dataset.tasks), [])
        ensure_quality(cfg, chunk, sandbox)
        done = min(start + args.chunk, len(sample_sols))
        elapsed = time.perf_counter() - t0
        print(f"  scored {done}/{len(sample_sols)} candidates ({elapsed:.0f}s, "
              f"~{elapsed / done * (len(sample_sols) - done):.0f}s left)", flush=True)
    print(f"scoring done in {time.perf_counter() - t0:.0f}s ({sandbox.n_runs} sandbox runs): "
          f"{resolve_path(cfg.data.quality_cache)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
