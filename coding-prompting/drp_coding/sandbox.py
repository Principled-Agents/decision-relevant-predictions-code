"""Running assertions, or a task's test suite, against a solution in a child process.

Each (program, assertion set) runs in one child process (sandbox_child.py) with a time
limit per assertion and a memory limit. If the child dies or hangs part-way, the
assertion it was on is TIMEOUT (killed) or CRASH, and the remaining assertions are run
again in a fresh child, so every assertion gets an outcome.

An outcome is what the judge sees: PASS, FAIL (an AssertionError), ERROR (<exception
type>), TIMEOUT, or CRASH; a program that does not load gives every assertion ERROR
(load:<type>), or TIMEOUT. No messages or tracebacks are passed on.

The child relies on Unix resource limits and SIGALRM: run it on Linux or macOS.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .assertions import PRELUDE_MODULES

CHILD = Path(__file__).resolve().parent / "sandbox_child.py"
TIMEOUT_S = 2.0  # per assertion (the prompts state it), and per test of a suite
MEMORY_MB = 512
WORKERS = 8  # child processes at a time

Outcomes = Tuple[str, ...]  # one label per assertion


@dataclass(frozen=True)
class QualityResult:
    """A run of a task's test suite: `passed` of `total` counted tests (the skipped and
    the unreached ones are not counted), the tests that timed out twice, the tests not
    reached within the time budget, and the counted tests that did not pass."""

    passed: int
    total: int
    timed_out: Tuple[int, ...] = ()
    unrun: Tuple[int, ...] = ()
    load_error: str = ""
    failed: Tuple[int, ...] = ()

    @property
    def excluded(self) -> Tuple[int, ...]:
        """The tests not counted: timed out, or not reached."""
        return self.timed_out + self.unrun


def _program_hash(program: str) -> str:
    return hashlib.sha1(program.encode("utf-8")).hexdigest()


class Sandbox:
    def __init__(self, timeout_s: float = TIMEOUT_S, memory_mb: int = MEMORY_MB, workers: int = WORKERS):
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb
        self.workers = workers
        self.python = sys.executable
        self._cache: Dict[tuple, Outcomes] = {}
        self._lock = threading.Lock()
        self._tmp = tempfile.mkdtemp(prefix="drp_sandbox_")

    def run(self, program: str, assertions: Sequence[str]) -> Outcomes:
        """The outcome of every assertion on the program."""
        key = (_program_hash(program), tuple(assertions))
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        outcomes = self._run_uncached(program, list(assertions))
        with self._lock:
            self._cache[key] = outcomes
        return outcomes

    def run_many(self, jobs: Sequence[Tuple[str, Sequence[str]]]) -> List[Outcomes]:
        """run() on many (program, assertions) jobs, each distinct job once, `workers` at a time."""
        unique = {}
        for program, assertions in jobs:
            unique.setdefault((_program_hash(program), tuple(assertions)), (program, tuple(assertions)))
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            done = dict(zip(unique, pool.map(lambda job: self.run(*job), unique.values())))
        return [done[(_program_hash(p), tuple(a))] for p, a in jobs]

    def _run_uncached(self, program: str, assertions: List[str]) -> Outcomes:
        results: Dict[int, str] = {}
        start = 0
        while start < len(assertions):
            batch = assertions[start:]
            spec = {"mode": "asserts", "program": program, "assertions": batch, "prelude": list(PRELUDE_MODULES),
                    "timeout_s": self.timeout_s, "memory_mb": self.memory_mb}
            # loading the program and each assertion get the time limit, plus slack for start-up and late signals
            lines, killed = self._run_child(spec, self.timeout_s * (len(batch) + 1) + 5.0)
            load_error = None
            got = {}
            for line in lines:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "load_error" in obj:
                    load_error = obj["load_error"]
                elif "index" in obj:
                    got[obj["index"]] = (f"ERROR ({obj['detail']})" if obj["status"] == "ERROR" and obj.get("detail")
                                         else obj["status"])
            if load_error is not None:
                label = "TIMEOUT" if load_error == "Timeout" else f"ERROR (load:{load_error})"
                for i in range(start, len(assertions)):
                    results[i] = label
                break
            n_done = 0
            for j in range(len(batch)):
                if j not in got:
                    break
                results[start + j] = got[j]
                n_done += 1
            if n_done == len(batch):
                break
            # the child died (or was killed) on assertion start + n_done
            results[start + n_done] = "TIMEOUT" if killed else "CRASH"
            start = start + n_done + 1
        return tuple(results[i] for i in range(len(assertions)))

    def _run_child(self, spec: dict, total_timeout: float) -> Tuple[List[str], bool]:
        """Run one child: (its stdout lines, whether it was killed at the time limit)."""
        proc = subprocess.Popen([self.python, "-I", str(CHILD)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, cwd=self._tmp, text=True)
        killed = False
        try:
            stdout, _ = proc.communicate(json.dumps(spec), timeout=total_timeout)
        except subprocess.TimeoutExpired:
            killed = True
            proc.kill()
            stdout, _ = proc.communicate()
        return (stdout or "").splitlines(), killed

    def run_quality(self, program: str, tests_code: str, entry_point: str, atol: float, max_tests: int,
                    skip: Sequence[int] = (), time_budget_s: float = 0.0) -> QualityResult:
        """Run a task's test suite (tests_code defines `inputs` and `results`), all but
        `skip`, within a wall-clock budget; a test the child died on counts as failed."""
        spec = {"mode": "quality", "program": program, "tests_code": tests_code, "entry_point": entry_point,
                "atol": atol, "max_tests": max_tests, "skip": list(skip), "time_budget_s": time_budget_s,
                "prelude": list(PRELUDE_MODULES), "timeout_s": self.timeout_s, "memory_mb": self.memory_mb}
        cap = (time_budget_s + 3 * self.timeout_s + 10.0) if time_budget_s else (2 * self.timeout_s * (max_tests + 2) + 10.0)
        total, passed, timed_out, unrun, failed = 0, 0, [], [], []
        for line in self._run_child(spec, cap)[0]:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "load_error" in obj:
                return QualityResult(0, 0, (), (), obj["load_error"])
            if "total" in obj:
                total = int(obj["total"]) - len([i for i in skip if i < int(obj["total"])])
            elif "unrun" in obj:
                unrun = [int(i) for i in obj["unrun"]]
            elif "index" in obj:
                if obj.get("ok"):
                    passed += 1
                else:
                    failed.append(int(obj["index"]))
                if obj.get("timeout"):
                    timed_out.append(int(obj["index"]))
        return QualityResult(passed, total - len(unrun), tuple(timed_out), tuple(unrun), "", tuple(failed))
