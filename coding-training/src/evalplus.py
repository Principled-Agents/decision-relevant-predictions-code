"""EvalPlus HumanEval+ (github.com/evalplus/evalplus): the release file of
tasks and the pre-generated LLM samples (data.load_dataset).

The dataset file (`HumanEvalPlus-<version>.jsonl.gz`, what `evalplus.data`
downloads) holds per task the prompt (imports, signature, docstring; for a
few tasks a helper function), the canonical solution body, the entry point,
the original HumanEval test inputs (`base_input`), the EvalPlus-generated
ones (`plus_input`), and a float tolerance. Expected outputs are not stored:
like EvalPlus, we run the canonical solution on every input once
(`ensure_expected_outputs`, cached next to the file) and compare programs to
those, exactly or within the tolerance for floats (sandbox_child.matches).
Tasks EvalPlus grades with a special oracle instead of comparing outputs
(`SPECIAL_ORACLE_TASKS`) are dropped: their output is not unique.

The samples (release v0.1.0): each zip holds `<prefix>/HumanEval_<n>/<k>.py`: a complete program, the
HumanEval prompt followed by the model's completion. Greedy runs have one
sample per task, the temperature runs 200. What scripts/score_evalplus.py
does with them, with the helpers here:
  - normalize each sample like every other solution (ast round-trip: the
    prompt's docstring, prints, asserts, and `if __name__` blocks go) and
    require that it parses and defines the entry point; generations cut off
    by the token limit do not parse and are dropped, not repaired;
  - dedupe by normalized text across models and temperatures, and against
    the task's canonical solution;
  - score every unique program on the task's hidden tests with the project's
    quality scoring.
scripts/dedupe_tests.py then keeps one hidden test per group of tests that
pass or fail together on every scored program, and scripts/select_evalplus.py
selects the correct and the incorrect solutions of each task from the scores
on the kept tests.
"""

import ast
import gzip
import hashlib
import json
import pickle
import re
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

# the sample zips (project-relative; artifacts/ is not checked in)
DEFAULT_SAMPLES_DIR = "artifacts/evalplus/humaneval"

# HumanEval tasks whose output EvalPlus checks with a task-specific oracle rather than by
# comparing to the canonical output (evalplus/eval/_special_oracle.py): any answer that
# satisfies a property is accepted, so there is no unique expected value to assert on.
SPECIAL_ORACLE_TASKS = ("HumanEval/32",)  # find_zero: any root of the polynomial

SAMPLE_RE = re.compile(r"(?:^|/)HumanEval_(\d+)/(\d+)\.py$")
ASSET_RE = re.compile(r"^(?P<model>.+)_temp_(?P<temp>[0-9.]+)\.(?P<ext>zip|jsonl)$")


def parse_asset_name(name: str) -> Optional[Tuple[str, float]]:
    """(model, temperature) from a release asset name such as
    `code-llama-7b_temp_0.8.zip`; None for other files (`HumanEvalPlusGT.zip`)."""
    m = ASSET_RE.match(Path(name).name)
    if not m:
        return None
    return m.group("model"), float(m.group("temp"))


def iter_zip_samples(zip_path: Path) -> Iterator[Tuple[int, int, str]]:
    """(HumanEval number, sample index, program text) for every sample in a zip."""
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            m = SAMPLE_RE.search(name)
            if m is None:
                continue
            text = zf.read(name).decode("utf-8", errors="replace").replace("\r\n", "\n")
            yield int(m.group(1)), int(m.group(2)), text


def he_task_id(number: int) -> str:
    """The loader's id of HumanEval task n (`HumanEval/n` in the release file)."""
    return f"evalplus/HumanEval_{number}"


# ------------------------------------------------------------------ the dataset file


def load_humaneval_plus(path: Path) -> List[dict]:
    """The rows of the release file (gzipped or plain jsonl), in file order."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def function_signature(prompt: str, entry_point: str) -> str:
    """`name(args) -> ret` of the entry point as declared in the prompt."""
    try:
        tree = ast.parse(prompt)
    except SyntaxError:
        return entry_point
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry_point:
            ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            return f"{entry_point}({ast.unparse(node.args)}){ret}"
    return entry_point


def task_description(prompt: str, entry_point: str) -> str:
    return f"Implement the Python function `{entry_point}` given its signature and docstring:\n\n{prompt.strip()}"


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
    """Run the canonical program on every input in a subprocess under a
    memory limit; per input (True, output) or (False, reason): an exception
    name, `_Timeout`, or `OutputTooLarge` for an output whose repr exceeds
    `max_output_chars` (a test module could not hold it, and no assertion
    could quote it). Raises if the program itself does not load or the run
    is killed."""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _EXPECTED_RUNNER],
        input=pickle.dumps((program, entry_point, list(inputs), timeout_s, memory_mb, max_output_chars)),
        capture_output=True, timeout=timeout_s * (len(inputs) + 1) + 30,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"canonical solution of {entry_point} failed to run: {proc.stderr[-500:]!r}")
    return pickle.loads(proc.stdout)


class unlimited_int_str:
    """Lift the interpreter's int <-> str digit limit while writing or
    compiling a test module: some HumanEval outputs are integers of
    thousands of digits (the sandbox child lifts it for itself)."""

    def __enter__(self):
        self.old = sys.get_int_max_str_digits()
        sys.set_int_max_str_digits(0)

    def __exit__(self, *exc):
        sys.set_int_max_str_digits(self.old)


def hidden_tests_module(inputs: Sequence, results: Sequence) -> str:
    """The `inputs` / `results` module text the sandbox's quality mode
    executes. Values are written with repr; `inf` and `nan` resolve to the
    math constants."""
    with unlimited_int_str():
        return f"from math import inf, nan\ninputs = {list(inputs)!r}\nresults = {list(results)!r}\n"


def _row_hash(row: dict, max_output_chars: int) -> str:
    key = json.dumps([row["prompt"], row["canonical_solution"], row["entry_point"], row["base_input"], row["plus_input"],
                      max_output_chars])
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def ensure_expected_outputs(rows: Sequence[dict], cache_path: Path, timeout_s: float = 10.0,
                            max_output_chars: int = 100_000, log=None) -> Dict[str, dict]:
    """task_id -> {"module", "dropped"}: the hidden-test module of
    base then plus inputs with the canonical solution's outputs; inputs the
    canonical solution fails on (an exception, the timeout, or an output over
    `max_output_chars`: HumanEval/130 `tri(1000000)` is a million-element
    list) are dropped and counted. Cached in `cache_path` keyed by a hash of
    the row and the cap, so a changed dataset recomputes."""
    cache: Dict[str, dict] = {}
    if cache_path.exists():
        with open(cache_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:  # a line cut short by a crash mid-write: recomputed below
                    continue
                cache[rec["task_id"]] = rec
    todo = [row for row in rows if cache.get(row["task_id"], {}).get("hash") != _row_hash(row, max_output_chars)]
    if todo and log is not None:
        log.info("evalplus: computing expected outputs of %d tasks with their canonical solutions", len(todo))
    out: Dict[str, dict] = {}
    with open(cache_path, "a") as f:
        for row in rows:
            rec = cache.get(row["task_id"])
            if rec is None or rec["hash"] != _row_hash(row, max_output_chars):
                inputs = list(row["base_input"]) + list(row["plus_input"])
                program = row["prompt"] + row["canonical_solution"]
                runs = expected_outputs(program, row["entry_point"], inputs, timeout_s, max_output_chars=max_output_chars)
                kept = [(i, r[1]) for i, r in zip(inputs, runs) if r[0]]
                module = hidden_tests_module([k[0] for k in kept], [k[1] for k in kept])
                with unlimited_int_str():
                    compile(module, "<tests>", "exec")  # every output must have a Python-readable repr
                rec = {"task_id": row["task_id"], "hash": _row_hash(row, max_output_chars), "module": module,
                       "dropped": len(inputs) - len(kept)}
                f.write(json.dumps(rec) + "\n")
                f.flush()
            out[row["task_id"]] = rec
    return out


def filter_hidden_module(module: str, kept: Sequence[int]) -> Tuple[str, int]:
    """The tests module restricted to the tests at the `kept` indices (in
    suite order, as scripts/dedupe_tests.py writes them): (module, the
    number of tests left out)."""
    ns: dict = {}
    with unlimited_int_str():
        exec(module, ns)  # noqa: S102 - our own module text
        inputs, results = ns["inputs"], ns["results"]
        idx = sorted(i for i in set(kept) if 0 <= i < len(inputs))
        new_module = hidden_tests_module([inputs[i] for i in idx], [results[i] for i in idx])
    return new_module, len(inputs) - len(idx)


# ------------------------------------------------------------------ the samples


def solution_suffix(model: str, temp: float, sample: int) -> str:
    """Id suffix of a sample after `<task_id>#`: no `#` or `|` (pair ids use them)."""
    model = re.sub(r"[^A-Za-z0-9.-]+", "-", model)
    return f"{model}-t{temp:g}-{sample}"


@dataclass(frozen=True)
class Candidate:
    task_id: str
    suffix: str
    model: str
    temp: float
    sample: int
    program: str  # normalized


def dedupe(candidates: Sequence[Candidate], canonical: Dict[str, str]) -> Tuple[List[Candidate], int]:
    """First occurrence of each (task, normalized program); copies of the
    task's canonical program are dropped too. Returns (kept, n_dropped)."""
    seen = {(t, p) for t, p in canonical.items()}
    kept = []
    for c in candidates:
        key = (c.task_id, c.program)
        if key in seen:
            continue
        seen.add(key)
        kept.append(c)
    return kept, len(candidates) - len(kept)
