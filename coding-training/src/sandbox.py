"""Execute assertion sets against a solution program in isolated subprocesses.

Each (program, assertion set) runs in one child process (see sandbox_child.py)
with a per-assertion time limit and a memory limit. If the child dies or hangs
part-way, the assertion it was on is marked TIMEOUT/CRASH and the remaining
assertions are re-run in a fresh child, so every assertion gets an outcome.

Outcomes are what the judge sees: PASS, FAIL (AssertionError), ERROR with the
exception type name, TIMEOUT, or CRASH. No messages or tracebacks are ever
passed on, so nothing about the solution's source can leak through them.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .assertions import PRELUDE_MODULES, AssertionSet
from .config import SandboxConfig

CHILD_PATH = Path(__file__).resolve().parent / "sandbox_child.py"

PASS, FAIL, ERROR, TIMEOUT, CRASH = "PASS", "FAIL", "ERROR", "TIMEOUT", "CRASH"


@dataclass(frozen=True)
class QualityResult:
    """Hidden-test run: `passed` of `total` counted tests (skipped tests are
    not counted); `timed_out` lists the tests that hit the time limit twice."""

    passed: int
    total: int
    timed_out: Tuple[int, ...] = ()
    unrun: Tuple[int, ...] = ()  # not reached within the time budget (not counted in total)
    load_error: str = ""
    failed: Tuple[int, ...] = ()  # counted tests not passed (timeouts included)

    @property
    def excluded(self) -> Tuple[int, ...]:
        return self.timed_out + self.unrun


@dataclass(frozen=True)
class Outcome:
    status: str
    detail: str = ""

    def label(self) -> str:
        """Text shown to the judge."""
        if self.status == ERROR and self.detail:
            return f"ERROR ({self.detail})"
        return self.status

    @property
    def passed(self) -> bool:
        return self.status == PASS


Outcomes = Tuple[Outcome, ...]


@dataclass(frozen=True)
class ExecSpec:
    """How a solution is executed: the program defines functions and is
    loaded into the assertion namespace; `timeout_s` is per assertion."""

    timeout_s: float = 2.0


def _program_hash(program: str) -> str:
    return hashlib.sha1(program.encode("utf-8")).hexdigest()


class Sandbox:
    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg
        self.python = cfg.python or sys.executable
        self._cache: "OrderedDict[Tuple[str, Tuple[str, ...]], Outcomes]" = OrderedDict()
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(max(1, cfg.workers))  # children running at once, all callers
        self._tmp = tempfile.mkdtemp(prefix="drp_sandbox_")
        self.n_runs = 0  # child processes launched (for stats)
        self.default_spec = ExecSpec(cfg.timeout_s)

    # -- single run ---------------------------------------------------------

    def run(self, program: str, assertions: AssertionSet, spec: Optional[ExecSpec] = None) -> Outcomes:
        spec = spec or self.default_spec
        key = (_program_hash(program), assertions.items, spec)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        # at most `workers` children at once across every caller (run_many from several threads, the Tinker
        # trainer's pipeline): the assertion timeout is wall-clock, so oversubscribed cores would time tests out
        with self._slots:
            outcomes = self._run_uncached(program, list(assertions.items), spec)
        with self._lock:
            self._cache[key] = outcomes
            if len(self._cache) > self.cfg.cache_size:
                self._cache.popitem(last=False)
        return outcomes

    def _run_uncached(self, program: str, assertions: List[str], spec: ExecSpec) -> Outcomes:
        results: Dict[int, Outcome] = {}
        start = 0
        while start < len(assertions):
            batch = assertions[start:]
            lines, killed = self._launch(program, batch, spec)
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
                    got[obj["index"]] = Outcome(obj["status"], obj.get("detail", ""))
            if load_error is not None:
                status = TIMEOUT if load_error == "Timeout" else ERROR
                detail = "" if status == TIMEOUT else f"load:{load_error}"
                for i in range(start, len(assertions)):
                    results[i] = Outcome(status, detail)
                break
            n_done = 0
            for j in range(len(batch)):
                if j in got:
                    results[start + j] = got[j]
                    n_done += 1
                else:
                    break
            if n_done == len(batch):
                break
            # The child died (or was killed) on assertion start + n_done.
            results[start + n_done] = Outcome(TIMEOUT if killed else CRASH)
            start = start + n_done + 1
        return tuple(results[i] for i in range(len(assertions)))

    def _launch(self, program: str, assertions: List[str], spec: ExecSpec) -> Tuple[List[str], bool]:
        """Run one child; returns (stdout lines, killed_by_timeout)."""
        child_spec = {
            "mode": "asserts",
            "program": program,
            "assertions": assertions,
            "prelude": list(PRELUDE_MODULES),
            "timeout_s": spec.timeout_s,
            "memory_mb": self.cfg.memory_mb,
        }
        # Loading the program and each assertion get the assertion timeout; add slack
        # for interpreter start-up and for signals that arrive late.
        total_timeout = spec.timeout_s * (len(assertions) + 1) + 5.0
        return self._run_child(child_spec, total_timeout)

    def _run_child(self, spec: dict, total_timeout: float) -> Tuple[List[str], bool]:
        proc = subprocess.Popen(
            [self.python, "-I", str(CHILD_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=self._tmp,
            text=True,
        )
        self.n_runs += 1
        killed = False
        try:
            stdout, _ = proc.communicate(json.dumps(spec), timeout=total_timeout)
        except subprocess.TimeoutExpired:
            killed = True
            proc.kill()
            stdout, _ = proc.communicate()
        return (stdout or "").splitlines(), killed

    # -- hidden test suites (quality scores) --------------------------------

    def _quality_spec(self, program: str, tests_code: str, entry_point: str, atol: float, max_tests: int,
                      timeout_s: float, skip: Sequence[int], time_budget_s: float) -> Tuple[dict, float]:
        spec = {
            "mode": "quality", "program": program, "tests_code": tests_code,
            "entry_point": entry_point, "atol": atol, "max_tests": max_tests, "skip": list(skip),
            "time_budget_s": time_budget_s, "prelude": list(PRELUDE_MODULES),
            "timeout_s": timeout_s, "memory_mb": self.cfg.memory_mb,
        }
        cap = (time_budget_s + 3 * timeout_s + 10.0) if time_budget_s else (2 * timeout_s * (max_tests + 2) + 10.0)
        return spec, cap

    def run_quality(self, program: str, tests_code: str, entry_point: str, atol: float,
                    max_tests: int, timeout_s: float, skip: Sequence[int] = (),
                    time_budget_s: float = 0.0) -> QualityResult:
        """Run the hidden tests (except `skip`) within a wall-clock budget.
        Tests not reached within the budget are reported as `unrun` and not
        counted; tests the child died on (killed / crashed) count as failed."""
        spec, cap = self._quality_spec(program, tests_code, entry_point, atol, max_tests, timeout_s, skip, time_budget_s)
        return self._parse_quality(self._run_child(spec, cap)[0], skip)

    @staticmethod
    def _parse_quality(lines: List[str], skip: Sequence[int]) -> QualityResult:
        total, passed, timed_out, unrun, failed = 0, 0, [], [], []
        for line in lines:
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

    # -- batched runs -------------------------------------------------------

    def run_many(self, jobs: Sequence[tuple]) -> List[Outcomes]:
        """Run many (program, assertion set[, ExecSpec]) jobs concurrently, deduplicated."""
        norm: List[Tuple[str, AssertionSet, ExecSpec]] = []
        for job in jobs:
            spec = job[2] if len(job) > 2 and job[2] is not None else self.default_spec
            norm.append((job[0], job[1], spec))
        unique: Dict[tuple, Tuple[str, AssertionSet, ExecSpec]] = {}
        for program, assertions, spec in norm:
            unique.setdefault((_program_hash(program), assertions.items, spec), (program, assertions, spec))
        keys = list(unique)
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.workers)) as pool:
            outs = list(pool.map(lambda k: self.run(*unique[k]), keys))
        by_key = dict(zip(keys, outs))
        return [by_key[(_program_hash(p), a.items, s)] for p, a, s in norm]
