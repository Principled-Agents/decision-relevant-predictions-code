from src.config import DataConfig
from src.data import PASS_RATE, Case, Dataset, Solution, _finish, normalize_program
from tests.conftest import BUGGY, make_dataset, make_task


def test_normalize_program_strips_scaffolding():
    src = '''
"""module doc"""
import math
N = 3
unused = 5
def f(x):
    """doc"""
    # comment
    return x + N

def g():
    """only a docstring"""

print(f(1))
assert f(1) == 4
if __name__ == "__main__":
    print(f(2))
'''
    out = normalize_program(src)
    assert out == "import math\nN = 3\n\ndef f(x):\n    return x + N\n\ndef g():\n    pass\n"
    assert normalize_program("def f(x:\n") is None


def test_task_split_is_seeded():
    tasks = {f"t/{i}": make_task(f"t/{i}") for i in range(10)}
    ds = _finish(tasks, [], DataConfig(), {})
    # all solutions of a task share a split; the same tasks are held out on every machine
    assert ds.eval_task_ids == ["t/7", "t/8"] and ds.train_task_ids == [f"t/{i}" for i in (0, 1, 2, 3, 4, 5, 6, 9)]
    assert _finish(tasks, [], DataConfig(eval_fraction=0.3, split_seed=5), {}).eval_task_ids == ["t/1", "t/2", "t/3"]
    ds = make_dataset(2)
    ds.train_task_ids, ds.eval_task_ids = ["t/0"], ["t/1"]
    assert {s.task_id for s in ds.solutions_for("eval")} == {"t/1"} and len(ds.solutions_for("train")) == 2


def test_cases_and_ground_truth():
    ds = make_dataset(1, with_hard=True, with_edge=True)
    # one correct and three buggy solutions: a pair of each type, every solution in one pair
    pairs = ds.cases_for("train", seed=0)
    assert sorted(c.pair_type for c in pairs) == ["buggy_vs_buggy", "correct_vs_buggy"]
    assert all(c.kind == "pair" for c in pairs) and PASS_RATE == "pass_rate"
    assert sorted(s.origin for c in pairs for s in c.solutions) == ["buggy", "canonical", "edge_buggy", "hard_buggy"]
    # deterministic order per seed, and the id reflects the order
    again = ds.cases_for("train", seed=0)
    assert [c.case_id for c in again] == [c.case_id for c in pairs]
    for c in pairs:
        assert c.case_id == f"t/0#{c.solutions[0].origin}|{c.solutions[1].origin}"
    assert ds.cases_for("all", seed=0) == pairs and ds.cases_for("eval", seed=0) == []
    # ground truth by pass rate
    cb = next(c for c in pairs if c.pair_type == "correct_vs_buggy")
    assert ds.better_index(cb) == [s.is_correct for s in cb.solutions].index(True)
    bb = next(c for c in pairs if c.pair_type == "buggy_vs_buggy")
    fracs = [ds.pass_frac(s.solution_id) for s in bb.solutions]
    assert fracs[0] != fracs[1] and ds.better_index(bb) == fracs.index(max(fracs))
    assert ds.pass_frac("t/0#hard_buggy") == 1 / 3 and ds.pass_frac("nope") is None
    # pairs with equal pass rates have no ground truth; they are still cases
    for s in bb.solutions:
        ds.pass_counts[s.solution_id] = (0, 3)
    assert ds.better_index(bb) is None
    assert [c.case_id for c in ds.cases_for("train", seed=0)] == [c.case_id for c in pairs]
    # correct-vs-buggy pairs go by the labels when the pass counts are missing
    ds.pass_counts = {}
    assert ds.better_index(cb) == [s.is_correct for s in cb.solutions].index(True) and ds.better_index(bb) is None


def test_better_index_is_the_pass_rate():
    a = Solution("t/0#a", "t/0", "def f(x):\n    return x\n", True, "correct")
    b = Solution("t/0#b", "t/0", BUGGY, False, "incorrect")
    ds = Dataset({"t/0": make_task("t/0")}, [a, b], ["t/0"], [])
    case = Case("t/0#a|b", "t/0", (a, b), "correct_vs_buggy")

    def better(qa, qb):
        ds.pass_counts = {s.solution_id: q for s, q in ((a, qa), (b, qb)) if q is not None}
        return ds.better_index(case)

    # by pass fraction, None on a tie
    assert better((1, 5), (7, 10)) == 1 and better((7, 10), (1, 5)) == 0 and better((1, 2), (5, 10)) is None
    # the pass rate is not a label check: a "correct" solution scoring below a buggy one ranks below it
    assert better((9, 10), (10, 10)) == 1
    # the labels when a fraction is unknown (never scored, or no counted test)
    assert better(None, (1, 2)) == 0 and better((1, 2), (0, 0)) == 0 and better(None, None) == 0
    same = Case("t/0#b|b", "t/0", (b, b), "buggy_vs_buggy")
    assert ds.better_index(same) is None


def test_label_filter_and_caps():
    task = make_task("t/0")
    other = "def f(x):\n    return 1 + x\n"  # correct, and not the text of the task's canonical program
    wrong = lambda k: f"def f(x):\n    return x + {k}\n"  # noqa: E731
    sols = [
        Solution("t/0#a", "t/0", wrong(2), True, "correct"),  # fails tests
        Solution("t/0#b", "t/0", other, False, "incorrect"),  # passes them all
        Solution("t/0#c", "t/0", wrong(3), False, "incorrect"),
        Solution("t/0#d", "t/0", wrong(4), False, "incorrect"),  # did not load: no counted test
        Solution("t/0#e", "t/0", wrong(5), False, "incorrect"),  # never scored
        Solution("t/1#a", "t/1", wrong(2), False, "incorrect"),
    ]
    counts = {"t/0#a": (1, 3), "t/0#b": (3, 3), "t/0#c": (0, 3), "t/0#d": (0, 0), "t/1#a": (2, 3)}

    def dataset():
        ds = Dataset({"t/0": task, "t/1": make_task("t/1")}, list(sols), ["t/0", "t/1"], [])
        ds.pass_counts = dict(counts)
        return ds

    # the labels as given: the solutions the tests contradict are dropped, and the unscored ones
    ds = dataset()
    assert ds.drop_unverified() == {"correct_failing": 1, "incorrect_passing": 1, "unscored": 2, "no_correct_left": 2}
    assert [s.solution_id for s in ds.solutions] == ["t/0#c", "t/1#a"]
    assert ds.tasks["t/0"].canonical_program == task.canonical_program  # no correct solution left: unchanged
    # as quality.ensure_quality does it: the labels follow the tests first, so only the unscored ones go
    ds = dataset()
    assert ds.relabel_by_tests() == 2
    assert [s.is_correct for s in ds.solutions] == [False, True, False, False, False, False]
    assert ds.drop_unverified() == {"correct_failing": 0, "incorrect_passing": 0, "unscored": 2, "no_correct_left": 1}
    assert [s.solution_id for s in ds.solutions] == ["t/0#a", "t/0#b", "t/0#c", "t/1#a"]
    # the task's canonical program is not among its correct solutions: the first of them takes its place
    assert ds.tasks["t/0"].canonical_program == other and ds.tasks["t/1"].canonical_program == task.canonical_program
    assert ds.drop_unverified()["no_correct_left"] == 1 and ds.tasks["t/0"].canonical_program == other
    # caps per task and label, in id order; 0 = no cap
    assert ds.cap_solutions(0, 0) == 0 and len(ds.solutions) == 4
    assert ds.cap_solutions(1, 1) == 1 and [s.solution_id for s in ds.solutions] == ["t/0#a", "t/0#b", "t/1#a"]
