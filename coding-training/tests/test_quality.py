from src.data import Dataset, HiddenTests, Solution, Task
from src.quality import ensure_quality
from src.sandbox import Sandbox
from tests.conftest import BUGGY, HARD_BUGGY, make_config, make_dataset, make_task


def test_ensure_quality_caches(tmp_path):
    cfg = make_config()
    cfg.data.quality_cache = str(tmp_path / "quality.jsonl")
    ds = make_dataset(1, with_hard=True, with_edge=True, scored=False)
    sb = Sandbox(cfg.sandbox)
    q = ensure_quality(cfg, ds, sb)
    assert q["t/0#canonical"] == (3, 3) and q["t/0#buggy"] == (0, 3) and q["t/0#hard_buggy"] == (1, 3)
    assert (tmp_path / "quality.jsonl").exists()
    assert all(s.is_correct == (s.origin == "canonical") for s in ds.solutions)  # labels unchanged here
    # what the tests' scored datasets are filled with (conftest.make_dataset)
    scored = make_dataset(1, with_hard=True, with_edge=True)
    assert ds.pass_counts == scored.pass_counts and ds.test_results == scored.test_results
    runs = sb.n_runs
    ds2 = make_dataset(1, with_hard=True, with_edge=True, scored=False)
    ensure_quality(cfg, ds2, sb)
    assert sb.n_runs == runs and ds2.pass_counts == q


def test_reference_timeouts_are_excluded_and_labels_follow_quality(tmp_path):
    cfg = make_config()
    cfg.data.quality_cache = str(tmp_path / "quality.jsonl")
    cfg.data.quality_timeout_s = 0.3
    # the "canonical" hangs on x == 5 and is wrong on x == 10; the "buggy" one is right everywhere
    task = Task("t/0", "d", "f", "f(x)", "def f(x):\n    while x == 5:\n        pass\n    return x + 1 if x < 10 else x\n",
                HiddenTests("inputs = [[1], [5], [10]]\nresults = [2, 6, 11]\n", 0.0))
    ds = Dataset({"t/0": task}, [
        Solution("t/0#canonical", "t/0", task.canonical_program, True, "canonical"),
        Solution("t/0#buggy", "t/0", "def f(x):\n    return x + 1\n", False, "buggy"),
    ], ["t/0"], [])
    q = ensure_quality(cfg, ds, Sandbox(cfg.sandbox))
    assert q["t/0#canonical"] == (1, 2) and q["t/0#buggy"] == (2, 2)  # test 1 excluded for both
    assert ds.test_results["t/0#canonical"] == (frozenset({2}), frozenset({1}))
    labels = {s.solution_id: s.is_correct for s in ds.solutions}
    assert labels == {"t/0#canonical": False, "t/0#buggy": True}
    # the task's reference is now the solution the tests found correct
    assert ds.tasks["t/0"].canonical_program == "def f(x):\n    return x + 1\n"
    cases = ds.cases_for("train")
    assert len(cases) == 1 and ds.better_index(cases[0]) == [s.origin for s in cases[0].solutions].index("buggy")


def test_unscored_solutions_are_dropped_and_caps_follow(tmp_path):
    cfg = make_config()
    cfg.data.quality_cache = str(tmp_path / "quality.jsonl")
    cfg.data.max_incorrect_per_task = 2
    task = make_task("t/0")
    other = "def f(x):\n    return 1 + x\n"  # correct, and not the text of the task's canonical program
    ds = Dataset({"t/0": task}, [
        Solution("t/0#correct0", "t/0", HARD_BUGGY, True, "correct"),  # fails tests: buggy by them
        Solution("t/0#incorrect0", "t/0", BUGGY, False, "incorrect"),
        Solution("t/0#incorrect1", "t/0", other, False, "incorrect"),  # passes them all: correct by them
        Solution("t/0#incorrect2", "t/0", "def f(x:\n", False, "incorrect"),  # does not load: unscored
        Solution("t/0#incorrect3", "t/0", "def f(x):\n    return x\n", False, "incorrect"),
    ], ["t/0"], [])
    sb = Sandbox(cfg.sandbox)
    q = ensure_quality(cfg, ds, sb)
    assert q["t/0#correct0"] == (1, 3) and q["t/0#incorrect0"] == (0, 3) and q["t/0#incorrect1"] == (3, 3)
    assert q["t/0#incorrect2"] == (0, 0) and q["t/0#incorrect3"] == (0, 3)
    # the unscored one is dropped, and of the three buggy ones the cap keeps the first two by id
    assert [(s.solution_id, s.is_correct) for s in ds.solutions] == [
        ("t/0#correct0", False), ("t/0#incorrect0", False), ("t/0#incorrect1", True)]
    assert ds.tasks["t/0"].canonical_program == other  # the surviving correct solution is the task's reference
    assert ds.better_index(ds.cases_for("train")[0]) is not None
    # cached: a second pass runs nothing
    runs = sb.n_runs
    ensure_quality(cfg, make_dataset(scored=False), sb)
    assert sb.n_runs > runs  # other solutions are scored ...
    runs = sb.n_runs
    ensure_quality(cfg, make_dataset(scored=False), sb)
    assert sb.n_runs == runs  # ... once
