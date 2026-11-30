import json
import zipfile

from src.config import DataConfig
from src.data import load_dataset
from src.evalplus import (
    Candidate, dedupe, ensure_expected_outputs, expected_outputs, function_signature, he_task_id, hidden_tests_module,
    iter_zip_samples, parse_asset_name, solution_suffix, unlimited_int_str,
)


def test_asset_names_and_ids():
    assert parse_asset_name("code-llama-7b_temp_0.8.zip") == ("code-llama-7b", 0.8)
    assert parse_asset_name("/x/y/gpt-4_temp_0.0.zip") == ("gpt-4", 0.0)
    assert parse_asset_name("codegen-2b_temp_0.zip") == ("codegen-2b", 0.0)
    assert parse_asset_name("wizardcoder-34b.jsonl") is None and parse_asset_name("HumanEvalPlusGT.zip") is None
    assert he_task_id(7) == "evalplus/HumanEval_7"
    assert solution_suffix("phind/code llama#v2", 0.8, 17) == "phind-code-llama-v2-t0.8-17"
    assert solution_suffix("gpt-4", 0.0, 0) == "gpt-4-t0-0"


def test_iter_zip_samples(tmp_path):
    z = tmp_path / "m_temp_0.8.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("JawTitan/EvalPlus/humaneval/m_temp_0.8/HumanEval_3/0.py", "def f():\r\n    return 3\r\n")
        zf.writestr("m_temp_0.8/HumanEval_12/7.py", "x")
        zf.writestr("m_temp_0.8/HumanEval_12/", "")
        zf.writestr("m_temp_0.8/eval_results.json", "{}")
    got = sorted(iter_zip_samples(z))
    assert got == [(3, 0, "def f():\n    return 3\n"), (12, 7, "x")]


def cand(task, suffix, program):
    return Candidate(task, suffix, "m", 0.8, 0, program)


def test_dedupe():
    cs = [cand("t", "a", "p1"), cand("t", "b", "p1"), cand("t", "c", "canon"), cand("u", "d", "p1"), cand("u", "e", "p2")]
    kept, dropped = dedupe(cs, {"t": "canon"})
    assert [c.suffix for c in kept] == ["a", "d", "e"] and dropped == 2


PROMPT = 'from typing import List\n\n\ndef add_one(x: int) -> int:\n    """Add one.\n    >>> add_one(1)\n    2\n    """\n'


def test_signature_and_hidden_tests_module():
    assert function_signature(PROMPT, "add_one") == "add_one(x: int) -> int"
    assert function_signature("def f(a, *b, c=1):\n    pass\n", "f") == "f(a, *b, c=1)"
    assert function_signature("not code(", "f") == "f"
    module = hidden_tests_module([[1], [2]], [(1, float("inf")), {1: "a"}])
    ns = {}
    exec(module, ns)
    assert ns["inputs"] == [[1], [2]] and ns["results"] == [(1, float("inf")), {1: "a"}]
    big = hidden_tests_module([[1]], [10 ** 5000])  # over the interpreter's int-to-str digit limit
    with unlimited_int_str():
        exec(big, ns)
    assert ns["results"] == [10 ** 5000]


def test_expected_outputs():
    program = PROMPT + "    if x == 5:\n        while True:\n            pass\n    if x == 6:\n        raise ValueError\n    return x + 1\n"
    runs = expected_outputs(program, "add_one", [[1], [5], [6], [2.5]], timeout_s=0.3)
    assert runs[0] == (True, 2) and runs[3] == (True, 3.5)
    assert runs[1] == (False, "_Timeout") and runs[2] == (False, "ValueError")
    huge = "def f(n):\n    return [0] * n\n"
    runs = expected_outputs(huge, "f", [[3], [10 ** 6], [10 ** 9]], timeout_s=5.0, memory_mb=512, max_output_chars=1000)
    assert runs[0] == (True, [0, 0, 0]) and runs[1] == (False, "OutputTooLarge") and runs[2] == (False, "MemoryError")


def make_rows():
    return [{
        "task_id": "HumanEval/0", "prompt": PROMPT, "entry_point": "add_one", "canonical_solution": "    return x + 1\n",
        "base_input": [[10], [1]], "plus_input": [[100], [3]], "atol": 0, "contract": "",
    }, {
        "task_id": "HumanEval/32", "prompt": "def find_zero(xs):\n    pass\n", "entry_point": "find_zero",
        "canonical_solution": "    return 0.0\n", "base_input": [[[1, 2]]], "plus_input": [], "atol": 1e-4, "contract": "",
    }]


def test_ensure_expected_outputs(tmp_path):
    rows = make_rows()
    rows[0]["plus_input"].append(["oops"])  # the canonical solution raises on this one: dropped
    cache = tmp_path / "expected.jsonl"
    exp = ensure_expected_outputs(rows, cache)
    ns = {}
    exec(exp["HumanEval/0"]["module"], ns)
    assert ns["inputs"] == [[10], [1], [100], [3]] and ns["results"] == [11, 2, 101, 4]
    assert exp["HumanEval/0"]["dropped"] == 1
    # cached: a second call recomputes nothing, a changed row recomputes that row
    n_lines = len(cache.read_text().splitlines())
    ensure_expected_outputs(rows, cache)
    assert len(cache.read_text().splitlines()) == n_lines
    rows[0]["canonical_solution"] = "    return x + 2\n"
    exp2 = ensure_expected_outputs(rows, cache)
    assert len(cache.read_text().splitlines()) == n_lines + 1
    exec(exp2["HumanEval/0"]["module"], ns)
    assert ns["results"] == [12, 3, 102, 5]


def test_load_evalplus(tmp_path):
    dataset = tmp_path / "HumanEvalPlus-test.jsonl"
    with open(dataset, "w") as f:
        for row in make_rows():
            f.write(json.dumps(row) + "\n")
    samples = [{
        "task_id": "evalplus/HumanEval_0", "humaneval_id": 0, "entry_point": "add_one", "n_candidates": 3,
        "correct": [{"id": "gpt-4-t0-0", "model": "gpt-4", "temp": 0.0, "sample": 0, "passed": 4, "total": 4,
                     "program": PROMPT + "    return 1 + x\n"}],
        "incorrect": [{"id": "m-t0.8-3", "model": "m", "temp": 0.8, "sample": 3, "passed": 3, "total": 4,
                       "program": 'def add_one(x):\n    """doc"""\n    return x + 1 if x < 5 else x\nprint(add_one(1))\n'},
                      {"id": "m-t0.8-4", "model": "m", "temp": 0.8, "sample": 4, "passed": 0, "total": 4,
                       "program": "def wrong_name(x):\n    return x\n"}],
    }, {"task_id": "evalplus/HumanEval_99", "correct": [{"id": "x", "program": "def f():\n    pass\n"}], "incorrect": []}]
    with open(tmp_path / "evalplus_he.jsonl", "w") as f:
        for rec in samples:
            f.write(json.dumps(rec) + "\n")
    cfg = DataConfig(evalplus_dataset=str(dataset), evalplus_files=[str(tmp_path / "evalplus_he.jsonl")],
                     evalplus_test_groups="", eval_fraction=0.0)
    ds = load_dataset(cfg)
    assert set(ds.tasks) == {"evalplus/HumanEval_0"}  # find_zero has a special oracle
    assert (tmp_path / "HumanEvalPlus-test.expected.jsonl").exists()
    task = ds.tasks["evalplus/HumanEval_0"]
    assert task.entry_point == "add_one" and task.signature == "add_one(x: int) -> int"
    assert task.description.startswith("Implement the Python function `add_one`") and "Add one." in task.description
    assert task.canonical_program == "from typing import List\n\ndef add_one(x: int) -> int:\n    return x + 1\n"
    assert task.hidden.atol == 0.0
    ns = {}
    exec(task.hidden.code, ns)
    assert ns["inputs"] == [[10], [1], [100], [3]] and ns["results"] == [11, 2, 101, 4]  # base, then plus tests
    # the canonical solution is the task's reference, not a solution to play on
    sols = {s.solution_id: s for s in ds.solutions}
    assert set(sols) == {"evalplus/HumanEval_0#gpt-4-t0-0", "evalplus/HumanEval_0#m-t0.8-3"}
    assert sols["evalplus/HumanEval_0#gpt-4-t0-0"].is_correct and sols["evalplus/HumanEval_0#gpt-4-t0-0"].origin == "correct"
    inc = sols["evalplus/HumanEval_0#m-t0.8-3"]
    assert not inc.is_correct and inc.origin == "incorrect"
    assert inc.program == "def add_one(x):\n    return x + 1 if x < 5 else x\n"  # normalized
    assert ds.train_task_ids == ["evalplus/HumanEval_0"] and ds.eval_task_ids == []
    assert ds.cases_for("train")  # quality unknown: by label
    # with test groups, the hidden suite is the kept tests, in suite order
    groups = tmp_path / "groups.jsonl"
    groups.write_text(json.dumps({"task_id": "evalplus/HumanEval_0", "kept": [3, 1]}) + "\n")
    kept = load_dataset(DataConfig(evalplus_dataset=str(dataset), evalplus_files=[], evalplus_test_groups=str(groups)))
    exec(kept.tasks["evalplus/HumanEval_0"].hidden.code, ns)
    assert ns["inputs"] == [[1], [3]] and ns["results"] == [2, 4]
