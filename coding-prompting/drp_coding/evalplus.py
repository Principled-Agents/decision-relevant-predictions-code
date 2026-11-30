"""HumanEval+ from EvalPlus (github.com/evalplus/evalplus): the tasks, their hidden tests,
and the normalization every program goes through.

The release file (data/evalplus/HumanEvalPlus-v0.1.10.jsonl.gz) holds per task the
prompt (imports, signature, docstring), the canonical solution's body, the entry point,
the test inputs (HumanEval's `base_input`, then EvalPlus's `plus_input`) and a float
tolerance. It holds no expected outputs: as EvalPlus does, they come from running the
canonical solution on every input (hidden_tests, cached next to the release file).
HumanEval/32 is left out: EvalPlus grades it with a special oracle (any root of the
polynomial will do), so its outputs are not unique.

Every program, the canonical ones and the samples alike, is normalized by an ast round
trip (normalize_program) that drops comments, docstrings and top-level scaffolding, so
two solutions cannot be told apart by formatting.
"""

import ast
import contextlib
import gzip
import hashlib
import json
import math
import pickle
import re
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .data import DATA

EVALPLUS = DATA / "evalplus"
RELEASE = EVALPLUS / "HumanEvalPlus-v0.1.10.jsonl.gz"
EXPECTED = EVALPLUS / "HumanEvalPlus-v0.1.10.expected.jsonl"  # computed by hidden_tests; not shipped
SAMPLES = EVALPLUS / "samples"  # EvalPlus's sample zips (scripts/data/download_evalplus.py); not shipped
SPECIAL_ORACLE_TASKS = ("HumanEval/32",)
MAX_PROGRAM_CHARS = 4000  # a longer normalized program is dropped


def task_id(row: dict) -> str:
    """Our id of a release row's task: HumanEval/7 is evalplus/HumanEval_7."""
    return f"evalplus/HumanEval_{int(row['task_id'].rsplit('/', 1)[1])}"


def load_tasks(path: Path = RELEASE) -> Dict[str, dict]:
    """The release rows by our task id, in release order, HumanEval/32 left out."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {task_id(row): row for row in rows if row["task_id"] not in SPECIAL_ORACLE_TASKS}


def description(row: dict) -> str:
    """The task as the agent and the judge read it."""
    return f"Implement the Python function `{row['entry_point']}` given its signature and docstring:\n\n{row['prompt'].strip()}"


def canonical_source(row: dict) -> str:
    return row["prompt"] + row["canonical_solution"]


def program_hash(program: str) -> str:
    """What the score records know a program by."""
    return hashlib.sha1(program.encode()).hexdigest()[:12]


@contextlib.contextmanager
def unlimited_int_digits():
    """Lift Python's limit on int <-> str conversions for the block: some test modules
    hold integers of thousands of digits."""
    old = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(0)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(old)


# ---------------------------------------------------------------------------
# The sample zips
# ---------------------------------------------------------------------------

_ASSET_RE = re.compile(r"^(?P<model>.+)_temp_(?P<temp>[0-9.]+)\.zip$")
_SAMPLE_RE = re.compile(r"(?:^|/)HumanEval_(\d+)/(\d+)\.py$")


def parse_asset_name(name: str) -> Optional[Tuple[str, float]]:
    """(model, temperature) of a sample zip's name (`code-llama-7b_temp_0.8.zip`), None for
    any other file. A greedy run can appear twice, as `_temp_0.zip` and `_temp_0.0.zip`."""
    m = _ASSET_RE.match(Path(name).name)
    return (m.group("model"), float(m.group("temp"))) if m else None


def iter_samples(zip_path: Path) -> Iterator[Tuple[str, int, str]]:
    """(task id, sample index, program text) of every sample in a zip, in the zip's order."""
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            m = _SAMPLE_RE.search(name)
            if m:
                text = zf.read(name).decode("utf-8", errors="replace").replace("\r\n", "\n")
                yield f"evalplus/HumanEval_{int(m.group(1))}", int(m.group(2)), text


def sample_suffix(model: str, temp: float, sample: int) -> str:
    """A sample's id after `<task_id>#`: `code-llama-7b-t0.8-145`."""
    return f"{re.sub(r'[^A-Za-z0-9.-]+', '-', model)}-t{temp:g}-{sample}"


def sample_zips(models=None, temps=None) -> List[Path]:
    """The sample zips in SAMPLES, in name order, of the given models and temperatures (all by default)."""
    out = []
    for p in sorted(SAMPLES.glob("*.zip")):
        parsed = parse_asset_name(p.name)
        if parsed and (models is None or parsed[0] in models) and (temps is None or parsed[1] in temps):
            out.append(p)
    return out


def gather_samples(zips: Sequence[Path], tasks: Dict[str, dict], canonical: Dict[str, str], counts) -> List[dict]:
    """The usable samples of the zips, in zip order, each normalized program of a task once
    (its first occurrence) and none equal to the task's canonical program: per sample
    {"task_id", "id" (the suffix), "model", "temp", "sample", "program"}."""
    seen = set(canonical.items())
    out = []
    for zip_path in zips:
        model, temp = parse_asset_name(zip_path.name)
        for t, sample, text in iter_samples(zip_path):
            counts["samples"] += 1
            if t not in tasks:
                counts["unknown_task"] += 1
                continue
            program, why = usable(text, tasks[t]["entry_point"])
            if program is None:
                counts[why] += 1
                continue
            if (t, program) in seen:
                counts["duplicates"] += 1
                continue
            seen.add((t, program))
            out.append({"task_id": t, "id": sample_suffix(model, temp, sample), "model": model, "temp": temp,
                        "sample": sample, "program": program})
    return out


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
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body.pop(0)
                if not body:
                    body.append(ast.Pass())


def _assigned_names(node: ast.AST) -> List[str]:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return [sub.id for t in targets for sub in ast.walk(t) if isinstance(sub, ast.Name)]


def normalize_program(source: str) -> Optional[str]:
    """The program's definitions, imports, and the top-level assignments the definitions
    refer to, docstrings stripped, through ast.unparse; everything else at the top level
    (prints, asserts, `if __name__` blocks, loops) goes. None if it does not parse.

    Not idempotent: a docstring that only becomes the first statement once the first pass
    has dropped what came before it goes in a second pass. Every program of the dataset
    was normalized twice (once when the samples were selected, once when the pairs were
    built), which build_pairs reproduces."""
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
    except Exception:  # noqa: BLE001 - a tree ast.unparse cannot write is a program we cannot use
        return None


def defines(program: str, entry_point: str) -> bool:
    """The program defines the entry point at the top level."""
    try:
        tree = _parse(program)
    except SyntaxError:
        return False
    return any(isinstance(n, _DEF_TYPES) and n.name == entry_point for n in tree.body)


def usable(source: str, entry_point: str) -> Tuple[Optional[str], str]:
    """(the normalized program, '') if the source parses, normalizes to at most
    MAX_PROGRAM_CHARS characters and defines the entry point; else (None, the reason)."""
    program = normalize_program(source)
    if program is None:
        return None, "unparsable"
    if len(program) > MAX_PROGRAM_CHARS:
        return None, "too_long"
    if not defines(program, entry_point):
        return None, "no_entry_point"
    return program, ""


# ---------------------------------------------------------------------------
# Hidden tests: the canonical solution's outputs on every input
# ---------------------------------------------------------------------------

_EXPECTED_RUNNER = r"""
import os, pickle, resource, signal, sys
out = os.fdopen(os.dup(1), "wb")
devnull = open(os.devnull, "w")
os.dup2(devnull.fileno(), 1)
sys.stdout = devnull
program, entry_point, inputs, timeout, memory_mb, max_output_chars = pickle.load(sys.stdin.buffer)
mem = memory_mb * 1024 * 1024
try:
    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
except (ValueError, OSError):
    pass
class _Timeout(Exception):
    pass
def _alarm(signum, frame):
    raise _Timeout()
signal.signal(signal.SIGALRM, _alarm)
sys.setrecursionlimit(5000)
sys.set_int_max_str_digits(0)
ns = {"__name__": "__canonical__"}
exec(program, ns)
fn = ns[entry_point]
results = []
for inp in inputs:
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        res = fn(*inp)
        text = repr(res)
        if len(text) > max_output_chars:
            results.append((False, "OutputTooLarge"))
        else:
            results.append((True, res))
    except BaseException as e:
        results.append((False, type(e).__name__))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
out.write(pickle.dumps(results))
out.flush()
"""


def expected_outputs(program: str, entry_point: str, inputs: Sequence, timeout_s: float = 10.0,
                     memory_mb: int = 2048, max_output_chars: int = 100_000) -> List[tuple]:
    """The canonical program run on every input in a child process (Unix: resource limits
    and SIGALRM): per input (True, output) or (False, why): the exception's name,
    `_Timeout`, or `OutputTooLarge` when the output's repr is longer than
    max_output_chars (HumanEval/130's tri(1000000) is a list of a million numbers)."""
    proc = subprocess.run([sys.executable, "-I", "-c", _EXPECTED_RUNNER],
                          input=pickle.dumps((program, entry_point, list(inputs), timeout_s, memory_mb, max_output_chars)),
                          capture_output=True, timeout=timeout_s * (len(inputs) + 1) + 30)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"the canonical solution of {entry_point} failed to run: {proc.stderr[-500:]!r}")
    return pickle.loads(proc.stdout)


def tests_module(inputs: Sequence, results: Sequence) -> str:
    """The module the sandbox runs a test suite from: `inputs` and `results`, written with
    repr (`inf` and `nan` resolve to the math constants)."""
    with unlimited_int_digits():
        return f"from math import inf, nan\ninputs = {list(inputs)!r}\nresults = {list(results)!r}\n"


def _row_hash(row: dict, max_output_chars: int) -> str:
    key = json.dumps([row["prompt"], row["canonical_solution"], row["entry_point"], row["base_input"], row["plus_input"],
                      max_output_chars])
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def hidden_tests(rows: Dict[str, dict], cache_path: Path = EXPECTED, max_output_chars: int = 100_000,
                 log=print) -> Dict[str, dict]:
    """task id -> {"module", "n_base", "dropped"}: the task's test suite, its base then its
    plus inputs with the canonical solution's outputs; the inputs the canonical solution
    fails on (an exception, the time limit, an output over max_output_chars) are dropped
    and counted. Computed once and cached in cache_path, keyed by a hash of the row."""
    cache: Dict[str, dict] = {}
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:  # a line cut short by a crash: computed again below
                    continue
                cache[rec["task_id"]] = rec
    todo = [t for t, row in rows.items() if cache.get(t, {}).get("hash") != _row_hash(row, max_output_chars)]
    if todo:
        log(f"computing the expected outputs of {len(todo)} tasks with their canonical solutions")
    out: Dict[str, dict] = {}
    with cache_path.open("a", encoding="utf-8") as f:
        for t, row in rows.items():
            rec = cache.get(t)
            if t in todo:
                inputs = list(row["base_input"]) + list(row["plus_input"])
                runs = expected_outputs(canonical_source(row), row["entry_point"], inputs, max_output_chars=max_output_chars)
                kept = [(i, r[1]) for i, r in zip(inputs, runs) if r[0]]
                module = tests_module([k[0] for k in kept], [k[1] for k in kept])
                with unlimited_int_digits():
                    compile(module, "<tests>", "exec")  # every output must have a repr Python reads back
                rec = {"task_id": t, "hash": _row_hash(row, max_output_chars), "module": module,
                       "n_base": len(row["base_input"]), "dropped": len(inputs) - len(kept)}
                f.write(json.dumps(rec) + "\n")
                f.flush()
            out[t] = rec
    return out


def load_module(module: str) -> Tuple[list, list]:
    """A tests module's (inputs, results)."""
    ns: dict = {}
    with unlimited_int_digits():
        exec(module, ns)  # noqa: S102 - our own module, written from the release's test data
    return ns["inputs"], ns["results"]


def kept_module(module: str, kept: Sequence[int]) -> str:
    """The tests module restricted to the tests at the `kept` indices (test_groups.jsonl)."""
    inputs, results = load_module(module)
    idx = sorted(i for i in set(kept) if 0 <= i < len(inputs))
    return tests_module([inputs[i] for i in idx], [results[i] for i in idx])


# ---------------------------------------------------------------------------
# Hidden tests as assertions
# ---------------------------------------------------------------------------


def _round_trips(value) -> bool:
    """repr(value) reads back as an equal value of the same type, on one line."""
    try:
        text = repr(value)
        back = ast.literal_eval(text)
    except Exception:  # noqa: BLE001 - anything odd is not offered
        return False
    try:
        return bool(back == value) and type(back) is type(value) and "\n" not in text
    except Exception:  # noqa: BLE001
        return False


def _contains_float(x) -> bool:
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple, set, frozenset)):
        return any(_contains_float(i) for i in x)
    if isinstance(x, dict):
        return any(_contains_float(i) for i in x.keys()) or any(_contains_float(i) for i in x.values())
    return False


def test_assertions(module: str, entry_point: str, atol: float) -> List[str]:
    """Every test of a tests module as an assertion, in suite order: `assert f(*inputs) ==
    expected`, or `assert abs(f(*inputs) - expected) <= tol` for a float result (the
    suite's tolerance, 1e-6 when it has none). A test whose inputs or expected value do
    not read back from their repr, or whose expected value holds floats inside a
    container (they would be compared exactly), has no assertion."""
    inputs, results = load_module(module)
    tol = atol if atol else 1e-6
    out = []
    with unlimited_int_digits():
        for inp, exp in zip(inputs, results):
            if not isinstance(inp, (list, tuple)) or not all(_round_trips(a) for a in inp):
                continue
            call = f"{entry_point}({', '.join(repr(a) for a in inp)})"
            if isinstance(exp, float) and math.isfinite(exp):
                src = f"assert abs({call} - {exp!r}) <= {tol!r}"
            elif _contains_float(exp) or not _round_trips(exp):
                continue
            else:
                src = f"assert {call} == {exp!r}"
            try:
                tree = ast.parse(src.strip())
                out.append(ast.unparse(tree.body[0]))
            except (SyntaxError, ValueError):
                continue
    return out
