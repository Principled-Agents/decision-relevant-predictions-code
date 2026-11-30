import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.assertions import AssertionSet, canonicalize_assertion  # noqa: E402
from src.config import Config  # noqa: E402
from src.data import Dataset, HiddenTests, Solution, Task  # noqa: E402


class CharTokenizer:
    """Tokenizer double: one id per character (offset so pad/eos are free)."""

    pad_token_id = 0
    eos_token_id = 3

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        text = "".join(f"<{m['role']}>\n{m['content']}\n</{m['role']}>\n" for m in messages)
        if add_generation_prompt:
            text += "<assistant>\n"
        return text

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) + 4 for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i - 4) for i in ids if i >= 4)


class ThinkOpenTokenizer(CharTokenizer):
    """Qwen-style template: the generation prompt ends with `<think>`."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return super().apply_chat_template(messages, tokenize, add_generation_prompt) + "<think>\n"


@pytest.fixture
def chat():
    from src.policy import ChatTokenizer

    return ChatTokenizer(CharTokenizer(), enable_thinking=False)


def make_task(task_id="t/1"):
    return Task(
        task_id=task_id,
        description="Write a function that returns its argument plus one.\n\nThe function is named `f` with signature `f(x)`.",
        entry_point="f",
        signature="f(x)",
        canonical_program="def f(x):\n    return x + 1\n",
        hidden=HiddenTests("inputs = [[1], [5], [10]]\nresults = [2, 6, 11]\n", 0.0),
    )


BUGGY = "def f(x):\n    return x + 2\n"  # wrong everywhere
HARD_BUGGY = "def f(x):\n    return x + 1 if x < 5 else x + 3\n"  # wrong for x >= 5
EDGE_BUGGY = "def f(x):\n    return x + 1 if x < 10 else x\n"  # wrong for x >= 10

# on make_task's three hidden tests, as quality.ensure_quality computes them: the pass counts (passed, total) and
# the per-test results (failed, excluded)
PASS_COUNTS = {"canonical": (3, 3), "buggy": (0, 3), "hard_buggy": (1, 3), "edge_buggy": (2, 3)}
TEST_RESULTS = {"canonical": (frozenset(), frozenset()), "buggy": (frozenset({0, 1, 2}), frozenset()),
                "hard_buggy": (frozenset({1, 2}), frozenset()), "edge_buggy": (frozenset({2}), frozenset())}


def make_dataset(n_tasks=1, with_hard=False, with_edge=False, scored=True):
    """Tasks with a correct solution ('canonical') and a buggy one ('buggy'),
    plus the buggy 'hard_buggy' and 'edge_buggy' when asked for. The pairing
    (Dataset.cases_for) makes one correct-vs-buggy pair of a task with one or
    two buggy solutions, and adds a buggy-vs-buggy pair with three. With
    `scored`, the pass counts and per-test results are filled in as
    quality.ensure_quality would compute them, so start sets are drawn and
    pairs are ranked without running the sandbox for it."""
    tasks, sols = {}, []
    for i in range(n_tasks):
        t = make_task(f"t/{i}")
        tasks[t.task_id] = t
        sols.append(Solution(f"{t.task_id}#canonical", t.task_id, t.canonical_program, True, "canonical"))
        sols.append(Solution(f"{t.task_id}#buggy", t.task_id, BUGGY, False, "buggy"))
        if with_hard:
            sols.append(Solution(f"{t.task_id}#hard_buggy", t.task_id, HARD_BUGGY, False, "hard_buggy"))
        if with_edge:
            sols.append(Solution(f"{t.task_id}#edge_buggy", t.task_id, EDGE_BUGGY, False, "edge_buggy"))
    ds = Dataset(tasks, sols, sorted(tasks), [])
    if scored:
        ds.pass_counts = {s.solution_id: PASS_COUNTS[s.origin] for s in sols}
        ds.test_results = {s.solution_id: TEST_RESULTS[s.origin] for s in sols}
    return ds


def make_config():
    cfg = Config()
    cfg.data.evalplus_test_groups = ""  # the tests' own tasks: their whole hidden suites, scored in the sandbox
    cfg.data.quality_full_cache = ""
    cfg.sandbox.timeout_s = 1.0
    cfg.sandbox.workers = 2
    cfg.judge.backend = "fake"
    cfg.mechanism.next_samples = 1
    cfg.pool.games_per_step = 2
    cfg.train.group_size = 4
    cfg.agent.thinking_budget_tokens = 100  # CharTokenizer: 1 token per character
    cfg.agent.answer_tokens = 300
    return cfg


def aset(*strings):
    """The assertion set of the given assert statements (canonicalized, deduped)."""
    return AssertionSet(tuple(dict.fromkeys(canonicalize_assertion(s) for s in strings)))
