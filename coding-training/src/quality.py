"""Quality scores: the fraction of a task's hidden tests a solution passes
(EvalPlus-style `inputs` / `results`). Computed once per solution and cached
in `data.quality_cache` (project-relative, checked in with the code since
the solution set is fixed), keyed by the solution id, a hash of its program,
and the test settings, so a changed normalization or cap recomputes.

Tests that the task's canonical solution itself times out on (twice) are
excluded for every solution of that task, so heavy tests do not turn into
failures for everyone. The correctness label becomes "passes every counted
hidden test", and solutions the tests leave unscored are dropped (see
Dataset.drop_unverified).
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

from .config import Config, resolve_path
from .data import Dataset, Solution, Task
from .sandbox import QualityResult, Sandbox
from .utils import JsonlWriter, get_logger, read_jsonl


def _key(solution_id: str, program: str, task: Task, cfg: Config) -> str:
    h = hashlib.sha1(program.encode()).hexdigest()[:12]
    key = f"{solution_id}|{h}|{cfg.data.quality_max_tests}|{cfg.data.quality_timeout_s}|{cfg.data.quality_time_budget_s}"
    # a changed test suite must not reuse old scores
    key += f"|tests:{hashlib.sha1(task.hidden.code.encode()).hexdigest()[:12]}:{task.hidden.atol:g}"
    return key


def program_hash(program: str) -> str:
    return hashlib.sha1(program.encode()).hexdigest()[:12]


def derive_record(full: dict, kept: Sequence[int]) -> dict:
    """A solution's scores on the tests at the `kept` indices (sorted suite
    positions), from its record on the whole suite (`failed` and `timed_out`
    indices, `total` counted): the tests it timed out on or did not reach are
    excluded, the rest counted; positions are those of the kept suite."""
    excluded = set(full.get("timed_out", []))
    failed = set(full.get("failed", []))
    reached = full["total"] + len(excluded)
    exc_k = [p for p, i in enumerate(kept) if i in excluded or i >= reached]
    fail_k = [p for p, i in enumerate(kept) if i in failed and i not in excluded and i < reached]
    total = len(kept) - len(exc_k)
    return {"passed": total - len(fail_k), "total": total, "timed_out": exc_k, "failed": fail_k,
            "load_error": full.get("load_error", "")}


def load_full_cache(cfg: Config) -> Dict[str, dict]:
    """The all-tests score cache (data.quality_full_cache) by task id and
    program hash, read off each record's key; empty when not configured."""
    if not cfg.data.quality_full_cache:
        return {}
    path = resolve_path(cfg.data.quality_full_cache)
    if not path.exists():
        raise FileNotFoundError(f"data.quality_full_cache not found: {path}")
    out = {}
    for rec in read_jsonl(path):
        sid, h = rec["key"].split("|", 2)[:2]
        out[f"{sid.rsplit('#', 1)[0]}|{h}"] = rec
    return out


def kept_tests(cfg: Config) -> Dict[str, List[int]]:
    """task_id -> the sorted kept suite indices (data.evalplus_test_groups); empty when unset."""
    if not cfg.data.evalplus_test_groups:
        return {}
    return {rec["task_id"]: sorted(rec["kept"]) for rec in read_jsonl(resolve_path(cfg.data.evalplus_test_groups))}


def ensure_quality(cfg: Config, dataset: Dataset, sandbox: Sandbox) -> Dict[str, Tuple[int, int]]:
    """Fill `dataset.pass_counts` (and `test_results`) for every solution,
    computing what the cache does not hold, then relabel correctness by the
    tests, drop the solutions they leave unverified, and apply the per-task
    caps. With data.quality_full_cache, a solution's scores on the kept
    tests are derived from its all-tests record (derive_record) rather than
    run. Returns the mapping."""
    log = get_logger()
    cache_path = resolve_path(cfg.data.quality_cache)
    cache: Dict[str, dict] = {}
    if cache_path.exists():
        for rec in read_jsonl(cache_path):
            cache[rec["key"]] = rec
    writer = JsonlWriter(cache_path)
    skip_by_task: Dict[str, Tuple[int, ...]] = {}
    full = load_full_cache(cfg)
    kept = kept_tests(cfg) if full else {}
    n_derived = 0

    def derived(s: Solution) -> Optional[dict]:
        rec = full.get(f"{s.task_id}|{program_hash(s.program)}")
        if rec is None and s.source_hash:
            rec = full.get(f"{s.task_id}|{s.source_hash}")
        if rec is None or s.task_id not in kept:
            return None
        return derive_record(rec, kept[s.task_id])

    def remember(s: Solution, rec: dict) -> None:
        dataset.pass_counts[s.solution_id] = (rec["passed"], rec["total"])
        dataset.test_results[s.solution_id] = (frozenset(rec.get("failed", [])), frozenset(rec.get("timed_out", [])))

    def run(sol: Solution, skip: Tuple[int, ...]) -> QualityResult:
        task = dataset.tasks[sol.task_id]
        return sandbox.run_quality(sol.program, task.hidden.code, task.entry_point, task.hidden.atol,
                                   cfg.data.quality_max_tests, cfg.data.quality_timeout_s, skip,
                                   cfg.data.quality_time_budget_s)

    def phase(solutions: List[Solution], label: str) -> None:
        nonlocal n_derived
        todo = []
        for s in solutions:
            k = _key(s.solution_id, s.program, dataset.tasks[s.task_id], cfg)
            rec = cache.get(k)
            if rec is None and full:
                rec = derived(s)
                if rec is not None:
                    rec = dict(rec, key=k, solution_id=s.solution_id)
                    writer.write(rec)
                    cache[k] = rec
                    n_derived += 1
            if rec is not None:
                remember(s, rec)
                if s.origin == "canonical":
                    skip_by_task[s.task_id] = tuple(rec.get("timed_out", []))
            else:
                todo.append((k, s))
        if not todo:
            return
        log.info("quality: computing hidden-test pass rates for %d %s solutions", len(todo), label)
        with ThreadPoolExecutor(max_workers=max(1, cfg.sandbox.workers)) as pool:
            results = list(pool.map(lambda item: run(item[1], skip_by_task.get(item[1].task_id, ())), todo))
        for (k, s), r in zip(todo, results):
            if s.origin == "canonical":
                # the reference's own timeouts and unrun tests are excluded for the whole task
                skip_by_task[s.task_id] = r.excluded
                r = QualityResult(r.passed, r.total - len(r.timed_out), r.timed_out, r.unrun, r.load_error,
                                  tuple(i for i in r.failed if i not in r.timed_out))
            rec = {"key": k, "solution_id": s.solution_id, "passed": r.passed, "total": r.total,
                   "timed_out": list(r.excluded), "failed": list(r.failed), "load_error": r.load_error}
            remember(s, rec)
            writer.write(rec)

    phase([s for s in dataset.solutions if s.origin == "canonical"], "canonical")
    phase([s for s in dataset.solutions if s.origin != "canonical"], "other")
    writer.close()
    if n_derived:
        log.info("quality: %d solutions' scores on the kept tests derived from %s", n_derived, cfg.data.quality_full_cache)

    n = len(dataset.pass_counts)
    if n:
        fr = lambda sols: [dataset.pass_frac(s.solution_id) for s in sols]
        mean = lambda xs: sum(x for x in xs if x is not None) / max(1, len([x for x in xs if x is not None]))
        log.info("quality: %d solutions scored; mean pass rate canonical %.3f, other %.3f",
                 n, mean(fr([s for s in dataset.solutions if s.origin == "canonical"])),
                 mean(fr([s for s in dataset.solutions if s.origin != "canonical"])))
    changed = dataset.relabel_by_tests()
    n_correct = sum(s.is_correct for s in dataset.solutions)
    log.info("quality: relabeled is_correct by hidden tests: %d labels changed; %d correct / %d buggy",
             changed, n_correct, len(dataset.solutions) - n_correct)
    before = len(dataset.solutions)
    counts = dataset.drop_unverified()
    n_correct = sum(s.is_correct for s in dataset.solutions)
    n_tasks = len({s.task_id for s in dataset.solutions})
    log.info("quality: dropped %d of %d solutions whose label the tests contradict (%s); "
             "%d correct / %d buggy remain on %d tasks",
             before - len(dataset.solutions), before, counts, n_correct, len(dataset.solutions) - n_correct, n_tasks)
    capped = dataset.cap_solutions(cfg.data.max_correct_per_task, cfg.data.max_incorrect_per_task)
    if capped:
        n_correct = sum(s.is_correct for s in dataset.solutions)
        log.info("quality: capped to %d correct / %d buggy per task: %d dropped, %d correct / %d buggy remain",
                 cfg.data.max_correct_per_task, cfg.data.max_incorrect_per_task, capped,
                 n_correct, len(dataset.solutions) - n_correct)
    return dataset.pass_counts
