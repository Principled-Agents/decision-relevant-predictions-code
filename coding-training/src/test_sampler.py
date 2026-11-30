"""Weighted samples of a task's tests for a pair of solutions: the start
sets Π_0 of the games and the contexts the distilled judge is trained on
(scripts/judge_data.py).

The pool of a case is the task's hidden tests as assertions (the kept ones
under data.evalplus_test_groups, at most data.test_pool_max_chars long;
task_candidates_indexed). Each test has a *kind* from its results on A
and on B: 'same' (both pass, or neither), 'A' (A passes, B does not), 'B'
(the other way round). The results are the solutions' per-test quality
results (Dataset.test_results, derived from the all-tests score cache: no
sandbox run).

A set of n tests, n uniform on 0..max, is drawn one test at a time
(weighted_draw): each draw picks a bucket, with probability 0.25 a 'same'
test, 0.125 a test favouring A, 0.125 one favouring B, and 0.5 any
distinguishing test ('A' or 'B', uniformly, so favouring each side at about
the rate such tests exist), then a uniformly random test of that bucket not
drawn yet; a bucket with nothing left is redrawn, and the draw stops early
when no bucket has anything left. The drawn assertions' actual outcomes
(what the judge is shown) come from a sandbox run of just those
(outcomes_many); a game runs its start set itself.
"""

import ast
import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .assertions import AssertionSet, canonicalize_assertion
from .evalplus import unlimited_int_str
from .sandbox import Outcomes

KIND_SAME, KIND_A, KIND_B = "same", "A", "B"
KINDS = (KIND_SAME, KIND_A, KIND_B)
# the draw's buckets and their probabilities: a bucket is the set of kinds it draws from
DEFAULT_BUCKETS: Tuple[Tuple[Tuple[str, ...], float], ...] = (
    ((KIND_SAME,), 0.25),
    ((KIND_A,), 0.125),
    ((KIND_B,), 0.125),
    ((KIND_A, KIND_B), 0.5),
)


# ---------------------------------------------------------------------------
# Candidates: hidden tests as assertions
# ---------------------------------------------------------------------------


def _round_trips(value) -> bool:
    """repr(value) evaluates back to an equal value (so the assertion means the test)."""
    try:
        text = repr(value)
        back = ast.literal_eval(text)
    except Exception:  # noqa: BLE001 - anything odd is not offered
        return False
    try:
        return bool(back == value) and type(back) is type(value) and "\n" not in text
    except Exception:  # noqa: BLE001
        return False


def _is_float(x) -> bool:
    return isinstance(x, float) and math.isfinite(x)


def _contains_float(x) -> bool:
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple, set, frozenset)):
        return any(_contains_float(i) for i in x)
    if isinstance(x, dict):
        return any(_contains_float(i) for i in x.keys()) or any(_contains_float(i) for i in x.values())
    return False


def _function_test_assertions_indexed(inputs, results, entry_point: str, atol: float, max_tests: int) -> List[Tuple[int, str]]:
    """(suite index, assertion) per hidden test, in suite order:
    `assert f(*inputs[i]) == results[i]`, or for a float result
    `assert abs(f(...) - r) <= tol` with the suite's tolerance (1e-6 when it
    has none), like the quality comparison. Tests whose inputs or expected
    value do not round-trip through repr, or whose expected value holds floats
    inside a container (they would be compared exactly), are left out; the
    returned list may therefore be shorter than the suite."""
    out = []
    tol = atol if atol else 1e-6
    for i, (inp, exp) in enumerate(list(zip(inputs, results))[:max_tests]):
        if not isinstance(inp, (list, tuple)) or not all(_round_trips(a) for a in inp):
            continue
        call = f"{entry_point}({', '.join(repr(a) for a in inp)})"
        if _is_float(exp):
            src = f"assert abs({call} - {exp!r}) <= {tol!r}"
        elif _contains_float(exp) or not _round_trips(exp):
            continue  # floats inside a container would be compared exactly; not offered
        else:
            src = f"assert {call} == {exp!r}"
        try:
            out.append((i, canonicalize_assertion(src)))
        except (SyntaxError, ValueError):
            continue
    return out


def task_candidates_indexed(task, max_tests: int, max_chars: int) -> List[Tuple[int, str]]:
    """The task's hidden tests as unique assertions of at most `max_chars`
    characters, in suite order, each with its index into the task's hidden
    suite (the kept suite under data.evalplus_test_groups), for looking its
    outcome up in a solution's per-test results (Dataset.test_results).
    `task.hidden.code` is trusted dataset code, executed in-process."""
    ns: dict = {}
    with unlimited_int_str():  # some suites hold integers of thousands of digits
        exec(task.hidden.code, ns)  # noqa: S102 - dataset test data, the same module the sandbox runs
        items = _function_test_assertions_indexed(ns["inputs"], ns["results"], task.entry_point, task.hidden.atol, max_tests)
    seen, out = set(), []
    for i, a in items:
        if a in seen or len(a) > max_chars:
            continue
        seen.add(a)
        out.append((i, a))
    return out


def task_candidates(task, max_tests: int, max_chars: int) -> List[str]:
    """The assertions of task_candidates_indexed, without their indices."""
    return [a for _, a in task_candidates_indexed(task, max_tests, max_chars)]


# ---------------------------------------------------------------------------
# The weighted draw
# ---------------------------------------------------------------------------


def kind_of_passes(a_passes: bool, b_passes: bool) -> str:
    """The kind of a test from whether each solution passes it (per-test results)."""
    if a_passes == b_passes:
        return KIND_SAME
    return KIND_A if a_passes else KIND_B


def weighted_draw(kinds: Sequence[str], n: int, rng: random.Random,
                  buckets: Sequence[Tuple[Sequence[str], float]] = DEFAULT_BUCKETS) -> List[int]:
    """Indices of up to `n` tests drawn from `kinds` (the kind of each test) as
    the module docstring says, in draw order. Deterministic given `rng`."""
    if n <= 0 or not kinds:
        return []
    total = sum(p for _, p in buckets)
    chosen: List[int] = []
    available = {k: [i for i, kind in enumerate(kinds) if kind == k] for k in KINDS}
    while len(chosen) < n:
        if all(len(available[k]) == 0 for k in KINDS):
            break
        r = rng.random() * total
        for members, p in buckets:
            r -= p
            if r < 0:
                break
        pool = [i for k in members for i in available[k]]
        if not pool:
            continue  # nothing of that bucket left: a new draw
        i = rng.choice(sorted(pool))
        chosen.append(i)
        available[kinds[i]].remove(i)
    return chosen


@dataclass
class CasePool:
    """A case's candidate tests: the assertions, their suite indices, and
    each test's kind."""

    items: List[str]
    indices: List[int]
    kinds: List[str]

    def __len__(self) -> int:
        return len(self.items)


class CandidatePool:
    """Renders and caches the candidate tests of cases with their kinds.
    `exec_spec(task)` is the engine's; `max_tests` and `max_chars` the
    limits of task_candidates_indexed (data.quality_max_tests,
    data.test_pool_max_chars). The kinds come from the per-test results of
    `dataset` (its test_results filled by quality.ensure_quality)."""

    def __init__(self, sandbox, exec_spec: Callable, max_tests: int, max_chars: int, dataset):
        self.sandbox = sandbox
        self.exec_spec = exec_spec
        self.max_tests = max_tests
        self.max_chars = max_chars
        self.dataset = dataset
        self._candidates: Dict[str, List[Tuple[int, str]]] = {}  # task_id -> (suite index, assertion)
        self._pools: Dict[str, CasePool] = {}  # case_id -> its pool

    def candidates(self, task) -> List[Tuple[int, str]]:
        """The task's tests as (suite index, assertion), within the limits."""
        if task.task_id not in self._candidates:
            self._candidates[task.task_id] = task_candidates_indexed(task, self.max_tests, self.max_chars)
        return self._candidates[task.task_id]

    def pool(self, case, task) -> CasePool:
        """The case's pool with each test's kind."""
        if case.case_id in self._pools:
            return self._pools[case.case_id]
        cands = self.candidates(task)
        (fa, xa), (fb, xb) = [self.dataset.test_results[sol.solution_id] for sol in case.solutions]
        passes = lambda i, failed, excluded: i not in failed and i not in excluded  # noqa: E731
        kinds = [kind_of_passes(passes(i, fa, xa), passes(i, fb, xb)) for i, _ in cands]
        p = CasePool([a for _, a in cands], [i for i, _ in cands], kinds)
        self._pools[case.case_id] = p
        return p

    def sample(self, case, task, n: int, rng: random.Random) -> Tuple[AssertionSet, List[int]]:
        """A weighted sample of up to `n` of the case's tests as an assertion
        set (in suite order) and the drawn indices (in draw order)."""
        p = self.pool(case, task)
        drawn = weighted_draw(p.kinds, n, rng)
        return AssertionSet(tuple(p.items[i] for i in sorted(drawn))), drawn

    def outcomes_many(self, items: Sequence[Tuple[object, object, AssertionSet]]) -> List[Tuple[Outcomes, ...]]:
        """Per (case, task, assertion set): the set's outcomes on each of the
        case's solutions, in one sandbox batch."""
        out: List[Optional[Tuple[Outcomes, ...]]] = [None] * len(items)
        jobs, spans = [], []
        for n, (case, task, assertions) in enumerate(items):
            if len(assertions) == 0:
                out[n] = tuple(() for _ in case.solutions)
                continue
            spec = self.exec_spec(task)
            spans.append((n, len(jobs), len(case.solutions)))
            jobs.extend((sol.program, assertions, spec) for sol in case.solutions)
        outs = self.sandbox.run_many(jobs) if jobs else []
        for n, i, k in spans:
            out[n] = tuple(outs[i:i + k])
        return out  # type: ignore[return-value]

    def forget(self, case_id: str) -> None:
        self._pools.pop(case_id, None)
