"""Checks of the shipped dataset against the code, and of the parsing of an agent's answer.

    python -m unittest discover tests          # from coding-prompting/
"""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drp_coding.assertions import parse_assertions  # noqa: E402
from drp_coding.data import CONSENSUS, PAIRS, RUN_ORDER, TASKS, read_jsonl, run_cases  # noqa: E402
from drp_coding.prompts import LEVELS, agent_messages, parse_report  # noqa: E402


def script(relative: str):
    """A script under scripts/, imported as a module."""
    path = ROOT / "scripts" / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestDataset(unittest.TestCase):
    def test_counts(self):
        tasks = read_jsonl(TASKS)
        pairs = read_jsonl(PAIRS)
        split = {t["task_id"]: t["split"] for t in tasks}
        self.assertEqual(len(tasks), 163)
        self.assertEqual(sum(s == "eval" for s in split.values()), 33)
        self.assertEqual(len(pairs), 990)
        self.assertEqual(sum(split[p["task_id"]] == "eval" for p in pairs), 182)

    def test_consensus(self):
        consensus = script("labels/consensus.py")
        for split, n in (("eval", 114), ("train", 101)):
            kept = consensus.consensus(consensus.split_labels(split))
            self.assertEqual(kept, read_jsonl(CONSENSUS[split]))
            self.assertEqual(len(kept), n)

    def test_run_order(self):
        built = script("data/run_order.py").build()
        self.assertEqual(built, json.loads(RUN_ORDER.read_text(encoding="utf-8")))
        self.assertEqual({k: len(v) for k, v in built.items()}, {"eval": 114, "train": 101, "figure4": 200})

    def test_games(self):
        """A run's games: the first pairs of the run order, labelled, in either order; and
        every prompt level renders for them."""
        ab, ba = run_cases("eval", "ab", 110), run_cases("eval", "ba", 110)
        self.assertEqual([i for i, _ in ab], list(range(110)))
        for (_, a), (_, b) in zip(ab, ba):
            self.assertEqual((a.programs, a.better_index), (b.programs[::-1], 1 - b.better_index))
        figure4 = run_cases("eval", "ab", 114, "figure4") + run_cases("train", "ab", 101, "figure4")
        self.assertEqual(len(figure4), 200)
        case = ab[0][1]
        for level in LEVELS:
            system, user = agent_messages(level, False, case.description, case.programs)
            self.assertTrue(system and all(program in user for program in case.programs), level)


class TestAnswers(unittest.TestCase):
    def test_assertions(self):
        self.assertEqual(parse_assertions("assert f( 1 )==2  # one\nassert f(2) == 3\nassert f(1) == 2"),
                         (("assert f(1) == 2", "assert f(2) == 3"), None))
        self.assertEqual(parse_assertions("import math\ndef g(x):\n    return x\nassert f(1) == g(2)"),
                         (("assert f(1) == g(2)",), None))
        self.assertEqual(parse_assertions("assert f(1) == 2\nassert f(2) =="), (("assert f(1) == 2",), None))
        self.assertEqual(parse_assertions(""), ((), None))
        self.assertEqual(parse_assertions("assert open('x')"), (None, "forbidden name 'open'"))
        self.assertEqual(parse_assertions("assert f.__code__"), (None, "forbidden dunder attribute '__code__'"))
        self.assertEqual(parse_assertions("x = f(1)\nassert x == 2"), (None, "top-level statement is not an assert: Assign"))
        self.assertEqual(parse_assertions("\n".join(f"assert f({i}) == {i}" for i in range(25))),
                         (None, "more than 24 assertions"))

    def test_report(self):
        self.assertEqual(parse_report("No tests.")[:2], (None, "no code block"))
        answer = "<think>```python\nassert False\n```</think>\nFirst:\n```python\nassert f(0) == 1\n```\n" \
                 "Final:\n```python\nassert f(1) == 2\n"  # the last block, cut off, is the set
        self.assertEqual(parse_report(answer)[:2], (("assert f(1) == 2",), None))


if __name__ == "__main__":
    unittest.main()
