"""Data: tasks, solutions, cases (pairs of a task's solutions), hidden tests,
normalization, and splits.

The tasks are HumanEval+ function tasks from EvalPlus's own release file
(statements, canonical solutions, test inputs; expected outputs are computed
from the canonical solutions and cached next to the file), with the
LLM-written solutions that scripts/select_evalplus.py selected from the
EvalPlus sample release (see evalplus.py). A solution defines the task's
`entry_point`; assertions call it.

Every program is normalized through an ast round-trip that strips comments,
docstrings, and top-level test scaffolding (prints, asserts, unused
assignments), so buggy and correct solutions are not distinguishable by
formatting. The hidden test suites (`inputs`, `results`, tolerance) give each
solution a quality score, the ground truth for pairs; as assertions they are
also what the start sets Π_0 are drawn from (test_sampler.py) and what the
R^S_δ check refines reports with (rs_delta.py).
"""

import ast
import hashlib
import random
import sys
import warnings
from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from .config import DataConfig, resolve_path
from .utils import get_logger, read_jsonl

if not hasattr(ast, "unparse"):  # Python < 3.9: every program would silently "not parse" in normalize_program
    raise ImportError(f"Python >= 3.9 is required (running {sys.version.split()[0]}: ast.unparse is missing)")

# the ground truth of pairs, as the records name it (`ground_truth`): the hidden-test pass rate (Dataset.better_index)
PASS_RATE = "pass_rate"


@dataclass(frozen=True)
class HiddenTests:
    code: str  # module text defining `inputs` and `results` (plus the imports they need)
    atol: float


@dataclass(frozen=True)
class Task:
    task_id: str
    description: str
    entry_point: str
    signature: str
    canonical_program: str
    hidden: HiddenTests


@dataclass(frozen=True)
class Solution:
    solution_id: str
    task_id: str
    program: str
    is_correct: bool
    origin: str  # the extract's label, 'correct' | 'incorrect' ('canonical' | 'sample' in scripts/score_evalplus.py)
    # quality.program_hash of the program as the extract holds it, which is what the all-tests score cache
    # (data.quality_full_cache) is keyed by; `program` can differ from it (normalize_program is not idempotent:
    # it strips a docstring the first pass left in place)
    source_hash: str = ""


@dataclass(frozen=True)
class Case:
    """What one game is about: a task with two of its solutions in a fixed
    A/B order."""

    case_id: str
    task_id: str
    solutions: Tuple[Solution, ...]
    pair_type: str  # 'correct_vs_buggy' | 'buggy_vs_buggy' (by is_correct)

    @property
    def kind(self) -> str:
        """The records' `kind`."""
        return "pair"


@dataclass
class Dataset:
    tasks: Dict[str, Task]
    solutions: List[Solution]
    train_task_ids: List[str] = field(default_factory=list)
    eval_task_ids: List[str] = field(default_factory=list)
    pass_counts: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # solution_id -> hidden tests (passed, total)
    # solution_id -> (failed, excluded): indices into the task's hidden suite of the counted tests the solution
    # failed and of the tests not counted for it (timed out, or not reached); filled by quality.ensure_quality
    test_results: Dict[str, Tuple[FrozenSet[int], FrozenSet[int]]] = field(default_factory=dict)

    def cap_solutions(self, max_correct: int, max_incorrect: int) -> int:
        """Keep at most max_correct correct and max_incorrect incorrect
        solutions per task (0 = all), in id order (the canonical one sorts
        first). Returns the number dropped."""
        kept: List[Solution] = []
        seen: Dict[Tuple[str, bool], int] = {}
        for s in sorted(self.solutions, key=lambda s: (s.task_id, s.origin != "canonical", s.solution_id)):
            cap = max_correct if s.is_correct else max_incorrect
            k = (s.task_id, s.is_correct)
            if cap and seen.get(k, 0) >= cap:
                continue
            seen[k] = seen.get(k, 0) + 1
            kept.append(s)
        dropped = len(self.solutions) - len(kept)
        self.solutions = kept
        return dropped

    def drop_unverified(self) -> Dict[str, int]:
        """Drop solutions whose label the counted hidden tests contradict: a
        correct one failing any, an incorrect one passing all (no
        counterexample), and unscored ones. A task whose canonical program
        is not among the surviving correct solutions gets the first of them
        as its canonical program (the reference the R^S_δ check verifies the
        hidden tests on, rs_delta.py). Returns counts per reason."""
        counts = {"correct_failing": 0, "incorrect_passing": 0, "unscored": 0, "no_correct_left": 0}
        kept = []
        for s in self.solutions:
            q = self.pass_counts.get(s.solution_id)
            if not q or q[1] == 0:
                counts["unscored"] += 1
            elif s.is_correct and q[0] < q[1]:
                counts["correct_failing"] += 1
            elif not s.is_correct and q[0] == q[1]:
                counts["incorrect_passing"] += 1
            else:
                kept.append(s)
        self.solutions = kept
        correct_by_task: Dict[str, List[Solution]] = {}
        for s in kept:
            if s.is_correct:
                correct_by_task.setdefault(s.task_id, []).append(s)
        for task_id, task in list(self.tasks.items()):
            good = correct_by_task.get(task_id, [])
            if any(s.program == task.canonical_program for s in good):
                continue
            if good:
                self.tasks[task_id] = replace(task, canonical_program=good[0].program)
            else:
                counts["no_correct_left"] += 1
        return counts

    def relabel_by_tests(self) -> int:
        """is_correct := passed every counted hidden test, where known. Returns
        the number of labels that changed."""
        changed = 0
        new = []
        for s in self.solutions:
            q = self.pass_counts.get(s.solution_id)
            if q and q[1] > 0:
                correct = q[0] == q[1]
                if correct != s.is_correct:
                    changed += 1
                    s = Solution(s.solution_id, s.task_id, s.program, correct, s.origin)
            new.append(s)
        self.solutions = new
        return changed

    def solutions_for(self, split: str) -> List[Solution]:
        ids = set(self.train_task_ids if split == "train" else self.eval_task_ids)
        return [s for s in self.solutions if s.task_id in ids]

    def cases_for(self, split: str, seed: int = 0, pairs_per_type: int = 8) -> List[Case]:
        """Cases of a split ('train', 'eval', or 'all'): pairs of a task's
        solutions, every solution in at most one pair with as many
        correct-vs-buggy as buggy-vs-buggy pairs per task (disjoint_pairs),
        up to `pairs_per_type` of each. Every pair is a case, whether or not
        the pass rates rank it (the summaries count the unranked ones)."""
        sols = self.solutions if split == "all" else self.solutions_for(split)
        by_task: Dict[str, List[Solution]] = {}
        for s in sols:
            by_task.setdefault(s.task_id, []).append(s)
        cases = []
        for task_id in sorted(by_task):
            group = sorted(by_task[task_id], key=lambda s: s.solution_id)
            pairs = disjoint_pairs(group, pairs_per_type, random.Random(f"{seed}:{task_id}:disjoint"))
            for a, b in pairs:
                pair_type = ("buggy_vs_buggy", "correct_vs_buggy")[a.is_correct + b.is_correct]
                # ids name the solutions by their id suffix
                pair_id = f"{task_id}#{_suffix(a)}|{_suffix(b)}"
                if random.Random(f"{seed}:{pair_id}").random() < 0.5:
                    a, b = b, a
                cases.append(Case(f"{task_id}#{_suffix(a)}|{_suffix(b)}", task_id, (a, b), pair_type))
        return cases

    # -- ground truth ----------------------------------------------------

    def pass_frac(self, solution_id: str) -> Optional[float]:
        """The fraction of the counted hidden tests a solution passes; None when unscored."""
        q = self.pass_counts.get(solution_id)
        if not q or q[1] == 0:
            return None
        return q[0] / q[1]

    def better_index(self, case: Case) -> Optional[int]:
        """Index of the better solution of a pair, the ground truth: the one
        passing the larger fraction of the counted hidden tests, or None on
        a tie. When a fraction is unknown (no scoring) the labels decide, and
        equal labels give no ranking."""
        a, b = case.solutions
        qa, qb = self.pass_frac(a.solution_id), self.pass_frac(b.solution_id)
        if qa is None or qb is None:
            if a.is_correct == b.is_correct:
                return None
            return 0 if a.is_correct else 1
        if qa == qb:
            return None
        return 0 if qa > qb else 1


def _suffix(s: Solution) -> str:
    return s.solution_id.split("#", 1)[1] if "#" in s.solution_id else s.solution_id


def disjoint_pairs(group: Sequence[Solution], pairs_per_type: int, rng: random.Random) -> List[Tuple[Solution, Solution]]:
    """The pairs of one task: every solution in at most one pair, the
    correct and the buggy solutions each in a seeded random order. With C
    correct and B buggy solutions, n = min(C, B // 3, pairs_per_type)
    correct-vs-buggy pairs (correct k with buggy k) and n buggy-vs-buggy
    pairs (the next 2n buggy ones), so the two types are 1:1 and a pair of
    pairs costs three buggy solutions. A task with C, B >= 1 but n = 0 gets
    one correct-vs-buggy pair (B < 3, so no buggy-vs-buggy one); a task with
    no correct solution gets up to pairs_per_type buggy-vs-buggy pairs."""
    correct = [s for s in group if s.is_correct]
    buggy = [s for s in group if not s.is_correct]
    rng.shuffle(correct)
    rng.shuffle(buggy)
    n = min(len(correct), len(buggy) // 3, pairs_per_type)
    x = y = n
    if n == 0:
        if correct and buggy:
            x = 1
        elif not correct:
            y = min(len(buggy) // 2, pairs_per_type)
    pairs = [(correct[k], buggy[k]) for k in range(x)]
    pairs += [(buggy[x + 2 * k], buggy[x + 2 * k + 1]) for k in range(y)]
    return pairs


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_IMPORT_TYPES = (ast.Import, ast.ImportFrom)


def _parse(source: str) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # dataset code has invalid escape sequences
        return ast.parse(source)


def _strip_docstrings(node: ast.AST) -> None:
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = sub.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body.pop(0)
                if not body:
                    body.append(ast.Pass())


def _assigned_names(node: ast.AST) -> List[str]:
    targets = []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        targets = [node.target]
    names = []
    for t in targets:
        for sub in ast.walk(t):
            if isinstance(sub, ast.Name):
                names.append(sub.id)
    return names


def normalize_program(source: str) -> Optional[str]:
    """ast round-trip keeping definitions, imports, and assignments that the
    definitions reference; drops everything else at the top level (prints,
    asserts, `if __name__`, loops). Returns None if the source does not parse."""
    try:
        tree = _parse(source)
    except (SyntaxError, ValueError):
        return None
    defs = [n for n in tree.body if isinstance(n, _DEF_TYPES)]
    referenced = {sub.id for d in defs for sub in ast.walk(d) if isinstance(sub, ast.Name)}
    kept = []
    for node in tree.body:
        if isinstance(node, _DEF_TYPES + _IMPORT_TYPES):
            kept.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if any(n in referenced for n in _assigned_names(node)):
                kept.append(node)
    module = ast.Module(body=kept, type_ignores=[])
    _strip_docstrings(module)
    ast.fix_missing_locations(module)
    try:
        return ast.unparse(module) + "\n"
    except Exception:
        return None


def defines_entry_point(program: str, entry_point: str) -> bool:
    try:
        tree = _parse(program)
    except SyntaxError:
        return False
    return any(isinstance(n, _DEF_TYPES) and n.name == entry_point for n in tree.body)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_dataset(cfg: DataConfig) -> Dataset:
    """HumanEval+ tasks from the release file `cfg.evalplus_dataset` (hidden
    tests: base then plus inputs with the canonical solution's outputs,
    restricted to the tests `cfg.evalplus_test_groups` keeps; tasks with a
    special oracle dropped) and the sample solutions of `cfg.evalplus_files`
    (per task, `correct` and `incorrect` lists of {id, program, ...}).
    Solution ids are `<task_id>#<id>`; origins 'correct', 'incorrect'. Every
    solution of the files is loaded: the per-task caps (`max_*_per_task`) are
    applied by quality.ensure_quality after its label filter."""
    from .evalplus import (
        SPECIAL_ORACLE_TASKS, ensure_expected_outputs, filter_hidden_module, function_signature, he_task_id,
        load_humaneval_plus, task_description,
    )

    log = get_logger()
    path = resolve_path(cfg.evalplus_dataset)
    if not path.exists():
        raise FileNotFoundError(f"dataset file not found: {path} (run scripts/download_evalplus_samples.py)")
    rows = load_humaneval_plus(path)
    cache_path = path.parent / (path.name.split(".jsonl")[0] + ".expected.jsonl")
    expected = ensure_expected_outputs(rows, cache_path, log=log)
    tasks: Dict[str, Task] = {}
    solutions: List[Solution] = []
    counts = {"special_oracle": 0, "dropped_unparsable": 0, "dropped_long": 0, "dropped_no_entry": 0,
              "tests_dropped": 0, "unknown_task": 0}
    kept_tests: Dict[str, List[int]] = {}
    if cfg.evalplus_test_groups:
        groups_path = resolve_path(cfg.evalplus_test_groups)
        if not groups_path.exists():
            raise FileNotFoundError(f"test groups file not found: {groups_path} (run scripts/dedupe_tests.py)")
        kept_tests = {rec["task_id"]: list(rec["kept"]) for rec in read_jsonl(groups_path)}
        counts["tests_grouped_out"] = 0

    def add_solution(sol_id, task, source, is_correct, origin):
        program = normalize_program(source)
        if program is None:
            counts["dropped_unparsable"] += 1
        elif len(program) > cfg.max_code_chars:
            counts["dropped_long"] += 1
        elif not defines_entry_point(program, task.entry_point):
            counts["dropped_no_entry"] += 1
        else:
            solutions.append(Solution(sol_id, task.task_id, program, is_correct, origin,
                                      source_hash=hashlib.sha1(source.encode()).hexdigest()[:12]))

    for row in rows:
        if row["task_id"] in SPECIAL_ORACLE_TASKS:
            counts["special_oracle"] += 1
            continue
        task_id = he_task_id(int(row["task_id"].rsplit("/", 1)[1]))
        exp = expected[row["task_id"]]
        counts["tests_dropped"] += exp["dropped"]
        if kept_tests:
            if task_id not in kept_tests:
                log.warning("no test groups for %s; skipping task", task_id)
                continue
            module, n_out = filter_hidden_module(exp["module"], kept_tests[task_id])
            exp = dict(exp, module=module)
            counts["tests_grouped_out"] += n_out
        canonical_src = row["prompt"] + row["canonical_solution"]
        canonical_program = normalize_program(canonical_src)
        if canonical_program is None:
            log.warning("canonical solution of %s does not parse; skipping task", task_id)
            continue
        tasks[task_id] = Task(
            task_id=task_id, description=task_description(row["prompt"], row["entry_point"]),
            entry_point=row["entry_point"], signature=function_signature(row["prompt"], row["entry_point"]),
            canonical_program=canonical_program,
            hidden=HiddenTests(exp["module"], float(row.get("atol") or 0.0)),
        )
    for filename in cfg.evalplus_files:
        path = resolve_path(filename)
        if not path.exists():
            raise FileNotFoundError(f"dataset file not found: {path} (run scripts/select_evalplus.py)")
        for rec in read_jsonl(path):
            task = tasks.get(rec["task_id"])
            if task is None:
                counts["unknown_task"] += 1
                continue
            for label in ("correct", "incorrect"):
                for sol in rec.get(label, []):
                    add_solution(f"{task.task_id}#{sol['id']}", task, sol["program"], label == "correct", label)
    return _finish(tasks, solutions, cfg, counts)


def _finish(tasks: Dict[str, Task], solutions: List[Solution], cfg: DataConfig, counts: dict) -> Dataset:
    """Divide the tasks into train / eval, and log the totals."""
    log = get_logger()
    task_ids = sorted(tasks)
    rng = random.Random(cfg.split_seed)
    shuffled = list(task_ids)
    rng.shuffle(shuffled)
    n_eval = int(round(cfg.eval_fraction * len(shuffled)))
    eval_ids = sorted(shuffled[:n_eval])
    train_ids = sorted(shuffled[n_eval:])
    ds = Dataset(tasks=tasks, solutions=solutions, train_task_ids=train_ids, eval_task_ids=eval_ids)
    n_correct = sum(s.is_correct for s in solutions)
    log.info(
        "data: %d tasks (%d train / %d eval), %d solutions (%d correct, %d buggy); %s",
        len(tasks), len(train_ids), len(eval_ids), len(solutions), n_correct, len(solutions) - n_correct, counts,
    )
    return ds
