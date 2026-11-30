import json
import random

from src.assertions import AssertionSet
from src.data import Case, Dataset, HiddenTests, Solution, Task
from src.quality import derive_record, ensure_quality, program_hash
from src.test_sampler import KIND_A, KIND_SAME, CandidatePool, task_candidates, task_candidates_indexed
from tests.conftest import BUGGY, HARD_BUGGY, make_config, make_task


def test_derive_record_maps_indices_onto_the_kept_suite():
    # a suite of 10 tests; the program reached 8 (total 6 counted + 2 excluded), failed 1 and 4, timed out on 2 and 5
    full = {"passed": 4, "total": 6, "timed_out": [2, 5], "failed": [1, 4]}
    kept = [0, 1, 2, 4, 7, 8, 9]  # positions 0..6 of the kept suite
    rec = derive_record(full, kept)
    assert rec["timed_out"] == [2, 5, 6]  # kept 2 (timed out) and kept 8, 9 (never reached)
    assert rec["failed"] == [1, 3]  # kept 1 and 4
    assert rec["total"] == 4 and rec["passed"] == 2 and rec["load_error"] == ""
    assert derive_record({"passed": 10, "total": 10, "timed_out": [], "failed": []}, kept) == {
        "passed": 7, "total": 7, "timed_out": [], "failed": [], "load_error": ""}


def test_task_candidates_indexed_keeps_suite_positions():
    task = make_task("t/1")
    indexed = task_candidates_indexed(task, 200, 2000)
    assert [a for _, a in indexed] == task_candidates(task, 200, 2000)
    assert [i for i, _ in indexed] == [0, 1, 2]
    assert task_candidates_indexed(task, 200, 10) == []  # every assertion is longer than 10 chars
    assert [i for i, _ in task_candidates_indexed(task, 200, 16)] == [0, 1]  # `assert f(10) == 11` is 18
    assert [i for i, _ in task_candidates_indexed(task, 2, 2000)] == [0, 1]  # the first max_tests tests


def _task(tests_code, atol=0.0):
    return Task("t/0", "d", "f", "f(x)", "def f(x):\n    pass\n", HiddenTests(tests_code, atol))


def test_task_candidates_forms():
    code = ("inputs = [[1], [2, 'a'], [[1, 2]], [3], [4], [5], [float('nan')]]\n"
            "results = [2, 'b', [3], 0.5, [0.1, 0.2], object(), 1]\n")
    out = task_candidates(_task(code), 100, 2000)
    assert out[0] == "assert f(1) == 2" and out[1] == "assert f(2, 'a') == 'b'" and out[2] == "assert f([1, 2]) == [3]"
    assert out[3] == "assert abs(f(3) - 0.5) <= 1e-06"  # float result: tolerance like the quality comparison
    assert len(out) == 4  # list of floats, non-literal result, and NaN input are left out
    assert task_candidates(_task(code, 0.01), 1, 2000)[0] == "assert f(1) == 2"
    assert task_candidates(_task("inputs = [[3]]\nresults = [0.5]\n", 0.01), 5, 2000) == ["assert abs(f(3) - 0.5) <= 0.01"]


def test_task_candidates_filters_and_dedupes():
    items = ["assert f(1) == 2", "assert f(5) == 6", "assert f(10) == 11"]
    task = make_task()
    assert task_candidates(task, 200, 150) == items
    assert task_candidates(task, 2, 150) == items[:2]
    assert task_candidates(task, 200, 15) == []  # every item is 16 chars
    # a repeated test is offered once, and a test of a 5000-digit integer only under a cap that long
    dup = _task("inputs = [[1], [2], [1], [10 ** 5000]]\nresults = [2, 3, 2, 7]\n")
    assert task_candidates_indexed(dup, 200, 150) == [(0, "assert f(1) == 2"), (1, "assert f(2) == 3")]
    assert [i for i, _ in task_candidates_indexed(dup, 200, 10000)] == [0, 1, 3]


class NoSandbox:
    def __getattr__(self, name):
        raise AssertionError("the sandbox must not run")


def test_candidate_pool_from_test_results_needs_no_sandbox():
    task = make_task("t/1")
    a = Solution("t/1#c", "t/1", task.canonical_program, True, "correct")
    b = Solution("t/1#h", "t/1", HARD_BUGGY, False, "incorrect")
    c = Solution("t/1#b", "t/1", BUGGY, False, "incorrect")
    ds = Dataset({"t/1": task}, [a, b, c], ["t/1"], [])
    # as quality.ensure_quality fills them: (failed, excluded) suite positions
    ds.test_results = {"t/1#c": (frozenset(), frozenset()), "t/1#h": (frozenset({1, 2}), frozenset()),
                       "t/1#b": (frozenset({0, 1}), frozenset({2}))}

    pool = CandidatePool(NoSandbox(), lambda t: None, 200, 512, ds)
    case = Case("t/1#c|h", "t/1", (a, b), "correct_vs_buggy")
    p = pool.pool(case, task)
    assert p.kinds == [KIND_SAME, KIND_A, KIND_A] and p.indices == [0, 1, 2]
    p2 = pool.pool(Case("t/1#h|b", "t/1", (b, c), "buggy_vs_buggy"), task)
    assert p2.kinds == [KIND_A, KIND_SAME, KIND_SAME]  # test 0: h passes, b fails; test 2: h fails, b excluded
    s, drawn = pool.sample(case, task, 8, random.Random(0))
    assert s == AssertionSet(tuple(p.items)) and sorted(drawn) == [0, 1, 2]
    assert pool.outcomes_many([(case, task, AssertionSet(()))]) == [((), ())]  # nothing to run


def test_ensure_quality_derives_the_scores_from_the_all_tests_cache(tmp_path):
    # how the runs load their solutions: the scores on the kept tests come from each program's record on the whole
    # suite, found by the hash of the program or of its text in the extract, and the sandbox does not run
    cfg = make_config()
    cfg.data.quality_cache = str(tmp_path / "quality.jsonl")
    cfg.data.quality_full_cache = str(tmp_path / "scores_all.jsonl")
    cfg.data.evalplus_test_groups = str(tmp_path / "groups.jsonl")
    # the kept tests 0, 2, 3 of a suite of five
    task = Task("t/0", "d", "f", "f(x)", "def f(x):\n    return x + 1\n",
                HiddenTests("inputs = [[1], [10], [20]]\nresults = [2, 11, 21]\n", 0.0))
    (tmp_path / "groups.jsonl").write_text(json.dumps({"task_id": "t/0", "kept": [3, 0, 2]}) + "\n")
    sols = [
        Solution("t/0#a", "t/0", "def f(x):\n    return 1 + x\n", False, "incorrect"),
        Solution("t/0#b", "t/0", "def f(x):\n    return x + 2\n", True, "correct", source_hash=program_hash("b as extracted")),
        Solution("t/0#c", "t/0", "def f(x):\n    return x + 3\n", False, "incorrect"),
    ]

    def full(sid, h, passed, total, timed_out, failed):
        return {"key": f"{sid}|{h}|2000|2.0|60.0|tests:0123456789ab:0", "solution_id": sid, "passed": passed, "total": total,
                "timed_out": timed_out, "failed": failed, "load_error": ""}

    (tmp_path / "scores_all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [
        full("t/0#some-run-7", program_hash(sols[0].program), 5, 5, [], []),  # scored under another sample's id
        full("t/0#b", sols[1].source_hash, 3, 5, [], [2, 4]),
        full("t/0#c", program_hash(sols[2].program), 1, 2, [1], [0]),  # reached three tests, timed out on one
    ]))

    def dataset():
        return Dataset({"t/0": task}, list(sols), ["t/0"], [])

    ds = dataset()
    q = ensure_quality(cfg, ds, NoSandbox())
    assert q == {"t/0#a": (3, 3), "t/0#b": (2, 3), "t/0#c": (1, 2)}
    # positions in the kept suite: b fails the kept test 2; c fails the kept test 0 and never reached the kept test 3
    assert ds.test_results == {"t/0#a": (frozenset(), frozenset()), "t/0#b": (frozenset({1}), frozenset()),
                               "t/0#c": (frozenset({0}), frozenset({2}))}
    assert [(s.solution_id, s.is_correct) for s in ds.solutions] == [("t/0#a", True), ("t/0#b", False), ("t/0#c", False)]
    assert ds.tasks["t/0"].canonical_program == sols[0].program
    # the derived scores are cached under the solutions' own keys: read back without the all-tests cache
    assert len((tmp_path / "quality.jsonl").read_text().splitlines()) == 3
    cfg.data.quality_full_cache = ""
    ds2 = dataset()
    assert ensure_quality(cfg, ds2, NoSandbox()) == q and ds2.test_results == ds.test_results
    assert len((tmp_path / "quality.jsonl").read_text().splitlines()) == 3
