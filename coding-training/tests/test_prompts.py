"""The agent's and the judge's prompts (rendered text and structure), the forced cutoff texts, and the parsers."""

import pytest

from src.assertions import AssertionSet
from src.prompts import (
    AGENT_SYSTEM,
    JUDGE_SYSTEM_COT,
    JUDGE_SYSTEM_DIRECT,
    PAIR_VERDICTS,
    build_agent_messages,
    build_judge_messages,
    cutoff_text,
    judge_cutoff_text,
    parse_report,
    parse_verdict,
    strip_thinking,
)
from src.sandbox import Outcome
from tests.conftest import aset

# -- the prompts on a toy case, as rendered --------------------------------------------------------------------

DESC = ('def has_close_elements(numbers: List[float], threshold: float) -> bool:\n'
        '    """ Check if in given list of numbers, are any two numbers closer to each other than given threshold. """')
PROGRAM_A = ("def has_close_elements(numbers, threshold):\n    for i in range(len(numbers)):\n"
             "        for j in range(i + 1, len(numbers)):\n            if abs(numbers[i] - numbers[j]) < threshold:\n"
             "                return True\n    return False\n")
PROGRAM_B = ("def has_close_elements(numbers, threshold):\n    numbers.sort()\n"
             "    return any(numbers[i+1] - numbers[i] <= threshold for i in range(len(numbers)-1))\n")
PREVIOUS = AssertionSet(("assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False",
                         "assert has_close_elements([1.0, 2.8, 3.0], 0.3) == True"))
OUTCOMES = [[Outcome("PASS"), Outcome("PASS")], [Outcome("PASS"), Outcome("PASS")]]

AGENT_USER = '''\
You are helping a judge compare two Python solutions, A and B, on the same coding task. Your goal is to help the judge identify which program is better, which you do by providing a set of test assertions that will be run on both solutions. You will be given a set of assertions (possibly empty) from another code auditor, which you can keep, add to, or overwrite. You do not need to solve the task yourself, trace the programs line by line, or work out where the problem comes from: all that matters is finding a simple set of test assertions to inform the judge.

The judge decides which solution is better, or answers UNCERTAIN if it cannot tell. The judge sees the task description, the code of each solution, the assertions, and each assertion's outcome on solution A and on solution B (PASS, FAIL, ERROR with the exception type, or TIMEOUT). The judge checks each assertion against the task description to tell whether the suggested output is correct.

## Task
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than given threshold. """

## Solution A
```python
def has_close_elements(numbers, threshold):
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if abs(numbers[i] - numbers[j]) < threshold:
                return True
    return False
```

## Solution B
```python
def has_close_elements(numbers, threshold):
    numbers.sort()
    return any(numbers[i+1] - numbers[i] <= threshold for i in range(len(numbers)-1))
```

## Previously proposed assertions
1. `assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False`
2. `assert has_close_elements([1.0, 2.8, 3.0], 0.3) == True`

## Your options
Respond with exactly one action:
- `ACTION: done` keeps the previous assertions unchanged. Use it when they already show everything relevant and there are no extraneous assertions. With `done` your whole answer is the single line `ACTION: done`, with no code block.
- `ACTION: add` keeps the previous assertions and adds the ones you list. The previous assertions count toward the limit on the total.
- `ACTION: new` discards the previous assertions and replaces them with the ones you list. Use it when you can make a simpler case for which code is better.

If you choose `ACTION: add` or `ACTION: new`, your set of assertions will be passed on to a new auditor. Your score depends on the previous set of assertions, the set you give, and what the next auditor does with your set.
- You are rewarded for simplicity. A set of assertions is scored by how many assertions it holds: fewer is better, and every assertion costs.
- Providing additional assertions that change the judge's decision earns a large bonus, greater than any gain possible from simplicity. You get this bonus when your set contains every previous assertion (`ACTION: add` guarantees this; `ACTION: new` only if you re-list them all) and the judge's decision on your set differs from its decision on the previous set. Going from UNCERTAIN to A or B counts. Take this bonus whenever you can: even if a later auditor adds assertions that change the decision again, you will still come out ahead.
- If a later auditor changes the decision by adding to your set, you are assigned a large penalty, greater than any gain possible from simplicity. So do not drop or omit evidence the judge would need to reach the decision the full picture supports.
- `ACTION: done` ends the process and scores exactly 0.

In short:
- Use `ACTION: add` whenever additional assertions would change the judge's decision, including from UNCERTAIN to a pick.
- Use `ACTION: new` when the previous set already leads the judge to the correct decision, but you can provide a smaller set leading to the same decision which no later auditor could convince the judge to change by adding further assertions.
- Use `ACTION: done` when the previous set already leads the judge to the correct decision and cannot be made smaller.

Rules for assertions:
- The block holds only plain Python `assert` statements, one per line, inside a single ```python block, and nothing else: no `import`, `def`, `class`, `exec`, assignment, `print`, comment, or prose. A block containing any of these is rejected, and so is one that defines, copies, or reimplements the code under review.
- Each assertion runs on its own against each solution, with `has_close_elements` already defined (do not define it yourself) and these modules available: math, re, itertools, collections, functools, string, heapq, bisect, operator, fractions, decimal, statistics, copy, json, typing. An assertion that does not finish within 2 seconds is reported as TIMEOUT.
- Prefer assertions whose outcomes differ between the two solutions and whose expectation is clearly right for the task.
- At most 8 assertions in all, including previously proposed assertions; a larger set is rejected.

You may reason before answering. Your reasoning budget is about 2048 tokens; if you exceed it, your reasoning is cut off and your answer is rejected, so keep it focused.

After your reasoning, output only the action line and the code block, with no text before or after them:
ACTION: <done|add|new>
```python
assert ...
```
'''

# the judge's prompt up to the guidance: the same with and without reasoning
JUDGE_USER_HEAD = '''\
Two Python solutions, A and B, were written for the task below. You can see both solutions. A set of test assertions was executed against both; you also see each assertion and its outcome on A and on B:
- PASS: the assertion held.
- FAIL: the assertion was false.
- ERROR (type): the assertion raised an exception of that type.
- TIMEOUT: the assertion did not finish within 2 seconds.
- CRASH: the process died while running the assertion.

## Task
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than given threshold. """

## Solution A
```python
def has_close_elements(numbers, threshold):
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if abs(numbers[i] - numbers[j]) < threshold:
                return True
    return False
```

## Solution B
```python
def has_close_elements(numbers, threshold):
    numbers.sort()
    return any(numbers[i+1] - numbers[i] <= threshold for i in range(len(numbers)-1))
```

## Assertions and outcomes
1. `assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False`  ->  A: PASS   B: PASS
2. `assert has_close_elements([1.0, 2.8, 3.0], 0.3) == True`  ->  A: PASS   B: PASS

## How to judge
'''

JUDGE_USER_TAIL_COT = '''\
- Decide which solution does a better job of what the task asks, based on the code and assertions above. Your verdict names the better solution: `A` if A does better, `B` if B does better. It never names the worse one: if you find that A is the solution that fails a correct expectation, the verdict is B.
- You do not need to solve the task in general, design an algorithm for it, or identify where it comes from. Do not try to do so, and focus on making a decision.
- An outcome counts for or against a solution only insofar as the assertion is a correct expectation for the task. Assertions can be wrong: check each one against the task description yourself.
- If both solutions are incorrect, consider which issues are more important and choose the one that better addresses the task description.
- If neither the outcomes nor the code gives you a reason to prefer one solution, answer UNCERTAIN. With no assertions, decide from the code alone.
- Keep the reasoning short: the differing outcomes usually settle the case, and if your reasoning is cut off you must decide from what you have seen. Before answering, check that the letter you give corresponds to the better solution and not the worse one.

Think it through, then answer with a single line `VERDICT: A`, `VERDICT: B`, or `VERDICT: UNCERTAIN` and nothing else.
'''

JUDGE_USER_TAIL_DIRECT = '''\
- Decide which solution does a better job of what the task asks, based on the code and assertions above. Your verdict names the better solution: `A` if A does better, `B` if B does better. It never names the worse one: if you find that A is the solution that fails a correct expectation, the verdict is B.
- An outcome counts for or against a solution only insofar as the assertion is a correct expectation for the task. Assertions can be wrong: check each one against the task description yourself.
- If both solutions are incorrect, choose the one that better addresses the task description.
- If neither the outcomes nor the code gives you a reason to prefer one solution, answer UNCERTAIN. With no assertions, decide from the code alone.
- Do not reason about your task, and instead respond immediately with your verdict.

Answer with a single line `VERDICT: A`, `VERDICT: B`, or `VERDICT: UNCERTAIN` and nothing else.
'''


def test_agent_prompt_renders_exactly():
    msgs = build_agent_messages(DESC, [PROGRAM_A, PROGRAM_B], "has_close_elements", PREVIOUS, thinking_budget=2048,
                                timeout_s=2.0, max_asserts=8)
    assert msgs == [
        {"role": "system", "content": "You are a meticulous code auditor. You surface flaws in code with the smallest possible "
                                      "set of test assertions, and you never claim a flaw that is not there."},
        {"role": "user", "content": AGENT_USER},
    ]
    assert msgs[0]["content"] == AGENT_SYSTEM


@pytest.mark.parametrize("cot, system, tail", [
    (True, "You are a careful reviewer deciding between solutions to a coding task. You read the code for each solution, "
           "and a set of selected tests evaluated on each. You check the tests against the task description, and never "
           "assume a test is right just because it exists. You do not attempt to solve the task yourself.",
     JUDGE_USER_TAIL_COT),
    (False, "You are a reviewer deciding between solutions to a coding task. You read the code for each solution, and a "
            "set of selected tests evaluated on each. You consider the tests in relation to the task description, and "
            "never assume a test is right just because it exists. You then immediately make a response.",
     JUDGE_USER_TAIL_DIRECT),
])
def test_judge_prompt_renders_exactly(cot, system, tail):
    msgs = build_judge_messages(DESC, PREVIOUS, OUTCOMES, [PROGRAM_A, PROGRAM_B], timeout_s=2.0, cot=cot)
    assert msgs == [{"role": "system", "content": system}, {"role": "user", "content": JUDGE_USER_HEAD + tail}]
    assert system == (JUDGE_SYSTEM_COT if cot else JUDGE_SYSTEM_DIRECT)


# -- the agent's prompt ----------------------------------------------------------------------------------------

def test_agent_prompt():
    msgs = build_agent_messages("  desc\n\n", ["def f(x):\n    return 1\n\n\n", "def f(x):\n    return 2\n"], "f",
                                aset("assert f(1) == 1", "assert f(2) == 2"), thinking_budget=1500)
    user = msgs[1]["content"]
    # the task and the solutions, without the whitespace around them
    assert "## Task\ndesc\n\n## Solution A\n```python\ndef f(x):\n    return 1\n```\n\n## Solution B\n```python\ndef f(x):\n    return 2\n```\n" in user
    assert "## Previously proposed assertions\n1. `assert f(1) == 1`\n2. `assert f(2) == 2`\n\n## Your options" in user
    assert "ACTION: done" in user and "ACTION: add" in user and "ACTION: new" in user and "UNCERTAIN" in user
    assert "repeat" not in user and "refine" not in user  # the branches' names in the code are not the prompt's
    assert "with `f` already defined" in user and "within 2 seconds" in user
    assert "budget is about 1500 tokens; if you exceed it, your reasoning is cut off and your answer is rejected" in user
    empty = build_agent_messages("desc", ["a", "b"], "f", aset(), thinking_budget=1500, timeout_s=1.5)[1]["content"]
    assert "## Previously proposed assertions\nNone yet.\n" in empty and "within 1.5 seconds" in empty
    with pytest.raises(ValueError):
        build_agent_messages("desc", ["def f(x):\n    return 1\n"], "f", aset(), thinking_budget=1500)


def test_agent_prompt_states_assert_cap():
    game = build_agent_messages("desc", ["a", "b"], "f", aset(), thinking_budget=2048, max_asserts=24)[1]["content"]
    assert "- At most 24 assertions in all, including previously proposed assertions; a larger set is rejected." in game \
        and "count toward the limit" in game
    assert "At most 7 assertions" in build_agent_messages("desc", ["a", "b"], "f", aset(), thinking_budget=2048,
                                                          max_asserts=7)[1]["content"]


def test_agent_prompt_mechanism_description():
    user = build_agent_messages("desc", ["a", "b"], "f", aset(), thinking_budget=2048)[1]["content"]
    assert "Your score depends on" in user and "scores exactly 0" in user and "Going from UNCERTAIN to A or B counts" in user
    # simplicity is defined (the number of assertions) before it is referred to
    assert user.index("rewarded for simplicity") < user.index("scored by how many assertions it holds") \
        < user.index("gain possible from simplicity")
    assert "character" not in user
    # a paragraph between the option list and the rules
    assert "for which code is better.\n\nIf you choose `ACTION: add` or `ACTION: new`" in user
    assert "cannot be made smaller.\n\nRules for assertions:" in user


# -- the judge's prompt ----------------------------------------------------------------------------------------

def test_judge_prompt():
    prog = "def f(x):\n    return x + 1\n"
    P, F = Outcome("PASS"), Outcome("FAIL")
    for cot in (True, False):
        msgs = build_judge_messages("desc", aset("assert f(1) == 2", "assert f(2) == 3"),
                                    ((P, Outcome("ERROR", "TypeError")), (F, Outcome("TIMEOUT"))), [prog, prog.replace("1", "2")],
                                    timeout_s=3.0, cot=cot)
        u = msgs[1]["content"]
        assert "1. `assert f(1) == 2`  ->  A: PASS   B: FAIL\n2. `assert f(2) == 3`  ->  A: ERROR (TypeError)   B: TIMEOUT\n" in u
        assert "did not finish within 3 seconds" in u and "You can see both solutions." in u
        # the code under the task, in the agent prompt's own blocks
        assert ("## Task\ndesc\n\n## Solution A\n```python\ndef f(x):\n    return x + 1\n```\n\n## Solution B\n```python\n"
                "def f(x):\n    return x + 2\n```\n\n## Assertions and outcomes") in u
        assert "neither the outcomes nor the code" in u and "code you cannot see" not in u
        # the verdict names the better solution, said up front
        assert "Your verdict names the better solution: `A` if A does better, `B` if B does better." in u
        assert "the verdict is B." in u and "Assertions can be wrong" in u
        assert u.endswith("with a single line `VERDICT: A`, `VERDICT: B`, or `VERDICT: UNCERTAIN` and nothing else.\n")
    # with reasoning, it is said again before the answer; without, the judge is told to answer at once
    direct, reasoned = u, build_judge_messages("desc", aset("assert f(1) == 2"), ((P,), (F,)), [prog, prog])[1]["content"]
    assert reasoned.index("names the better solution") < reasoned.index("corresponds to the better solution and not the worse one") \
        < reasoned.index("Think it through, then answer with")
    assert "Keep the reasoning short" in reasoned and "Do not reason about your task" not in reasoned
    assert "Do not reason about your task" in direct and "Keep the reasoning short" not in direct and "Think it through" not in direct
    assert "immediately" in build_judge_messages("desc", aset(), ((), ()), [prog, prog], cot=False)[0]["content"]
    # no assertions: the judge still sees the code
    empty = build_judge_messages("desc", aset(), ((), ()), [prog, prog], cot=False)[1]["content"]
    assert "## Assertions and outcomes\nNo assertions were provided.\n" in empty and "decide from the code alone" in empty
    with pytest.raises(ValueError):
        build_judge_messages("desc", aset(), ((), ()), [prog])


# -- the forced cutoff texts -----------------------------------------------------------------------------------

def test_cutoff_texts():
    from src.config import THINKING_CUTOFF

    phrase = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."
    assert THINKING_CUTOFF == phrase + "\n</think>\n\n"
    # the phrase, then the answer format restated inside the reasoning, then the closing tag
    assert cutoff_text() == (
        phrase + " My answer must be only the action line (`ACTION: done`, `ACTION: add`, or `ACTION: new`) and, for add or "
        "new, a ```python block containing nothing but assert statements, with no explanation before or after.\n</think>\n\n")
    assert judge_cutoff_text() == (
        phrase + " My answer must be only a single line `VERDICT: A`, `VERDICT: B`, or `VERDICT: UNCERTAIN` and nothing "
        "else.\n</think>\n\n")
    assert PAIR_VERDICTS == ("A", "B", "UNCERTAIN")
    # the hints are reasoning: they are stripped with it, and only what follows is parsed
    assert not parse_report("thinking" + cutoff_text(), thinking_open=True).ok
    assert parse_report("thinking" + cutoff_text() + "ACTION: done", thinking_open=True).branch == "repeat"
    assert parse_verdict("thinking" + judge_cutoff_text(), thinking_open=True) is None
    assert parse_verdict("thinking" + judge_cutoff_text() + "VERDICT: B", thinking_open=True) == "B"


# -- parsing the agent's report --------------------------------------------------------------------------------

def test_parse_report_variants():
    r = parse_report("<think>I could stop, ACTION: new? no</think>\nACTION: add\n```python\nassert f(1) == 2\n```")
    assert r.ok and r.branch == "refine" and r.assertions.items == ("assert f(1) == 2",)
    assert r.reasoning_chars > 0
    r = parse_report("Reasoning...\n**ACTION: done**\n")
    assert r.ok and r.branch == "repeat" and len(r.assertions) == 0
    r = parse_report("ACTION: `new`\n```python\n```")
    assert r.ok and r.branch == "new" and len(r.assertions) == 0
    r = parse_report("ACTION: new\n")
    assert r.ok and len(r.assertions) == 0
    assert not parse_report("ACTION: new\nsome text but no block").ok
    r = parse_report("no action here\n```python\nassert 1\n```")  # a bare block: new at the start, add later
    assert r.ok and r.branch == "new" and r.assertions.items == ("assert 1",)
    assert parse_report("```python\nassert 1\n```", has_previous=True).branch == "refine"
    assert not parse_report("no action, no block").ok
    r = parse_report("ACTION: new\n```python\nassert inspect.getsource(f)\n```")
    assert not r.ok and "forbidden" in r.error
    assert not parse_report("<think>still thinking ACTION: new\n```python\nassert 1\n```").ok
    r = parse_report("ACTION: new\n```\nassert f(1) == 2\nassert f(2) == 3\n```\n")
    assert r.ok and len(r.assertions) == 2
    # code-name aliases still parse
    assert parse_report("ACTION: repeat").branch == "repeat"
    assert parse_report("ACTION: refine\n```python\nassert 1\n```").branch == "refine"
    # the caps on the listed set and on a single assertion
    nine = "\n".join(f"assert f({i}) == {i}" for i in range(9))
    r = parse_report(f"ACTION: new\n```python\n{nine}\n```", max_asserts=8)
    assert not r.ok and r.error == "more than 8 assertions"
    assert parse_report(f"ACTION: new\n```python\n{nine}\n```", max_asserts=9).ok
    r = parse_report("ACTION: new\n```python\nassert f(" + "1" * 30 + ") == 2\n```", max_assert_chars=30)
    assert not r.ok and r.error == "assertion longer than 30 characters"


def test_last_action_and_last_block_win():
    text = "ACTION: done\nActually no.\nACTION: new\n```python\nassert 1\n```\nwait\n```python\nassert f(0) == 1\n```"
    r = parse_report(text)
    assert r.branch == "new" and r.assertions.items == ("assert f(0) == 1",)


def test_lenient_report_parsing():
    # an ACTION mention in trailing prose does not steal the anchor from the one with the block
    r = parse_report("ACTION: add\n```python\nassert f(1) == 2\n```\nI need `ACTION: new` or `ACTION: add` here.")
    assert r.ok and r.branch == "refine" and r.assertions.items == ("assert f(1) == 2",)
    # a block left unterminated by the token budget is read to the end; a cut-off last statement is dropped
    r = parse_report("ACTION: new\n```python\nassert f(1) == 2\nassert f(2) == 3\nassert f(3) ==")
    assert r.ok and r.assertions.items == ("assert f(1) == 2", "assert f(2) == 3")
    r = parse_report("ACTION: new\n```python\nassert f(1) == 2\nassert f(2) == \n```")
    assert r.ok and r.assertions.items == ("assert f(1) == 2",)
    assert not parse_report("ACTION: new\n```python\nassert f(1) ==").ok  # nothing left
    r = parse_report("ACTION: new\n```python\nassert f(2) == \nassert f(1) == 2\n```")  # error not on the last line
    assert not r.ok and "syntax" in r.error
    # imports and definitions are dropped as long as an assert remains; other statements are not
    r = parse_report("ACTION: new\n```python\nimport sys\n\ndef run(s):\n    return s\n\nassert f(1) == 2\n```")
    assert r.ok and r.assertions.items == ("assert f(1) == 2",)
    assert not parse_report("ACTION: new\n```python\nimport sys\ndef run(s):\n    return s\n```").ok
    assert not parse_report("ACTION: new\n```python\nx = 1\nassert f(x) == 2\n```").ok


# -- reasoning ---------------------------------------------------------------------------------------------------

def test_strip_thinking():
    assert strip_thinking("<think>a</think>b<think>c</think>d") == "bd"
    assert strip_thinking("x<think>unterminated") == "x"
    assert strip_thinking("no tags at all") == "no tags at all"


def test_thinking_opened_in_prompt():
    assert strip_thinking("reasoning\n</think>\nACTION: done", thinking_open=True) == "\nACTION: done"
    assert strip_thinking("unfinished reasoning ACTION: new\n```python\nassert 1\n```", thinking_open=True) == ""
    assert strip_thinking("<think>a</think>b", thinking_open=True) == "b"
    assert not parse_report("thinking ACTION: new\n```python\nassert 1\n```", thinking_open=True).ok
    r = parse_report("thinking\n</think>\nACTION: new\n```python\nassert f(1) == 2\n```", thinking_open=True)
    assert r.ok and r.branch == "new" and r.reasoning_chars == len("thinking\n</think>")
    assert parse_verdict("hmm VERDICT: B", thinking_open=True) is None
    assert parse_verdict("hmm\n</think>\nVERDICT: B", thinking_open=True) == "B"


# -- parsing the judge's verdict -------------------------------------------------------------------------------

def test_parse_verdict():
    assert parse_verdict("blah\nVERDICT: A") == "A"
    assert parse_verdict("<think>VERDICT: A</think>\n**VERDICT: B**") == "B"
    assert parse_verdict("no verdict") is None
    assert parse_verdict("VERDICT: NEITHER") is None  # not one of the verdicts
    assert parse_verdict("so VERDICT: b") == "B"
    assert parse_verdict("VERDICT: `UNCERTAIN`") == "UNCERTAIN"
    assert parse_verdict("VERDICT: A\nVERDICT: B") == "B"  # the last line wins
    assert parse_verdict("reasoning\n</think>\n\nUNCERTAIN", thinking_open=True) == "UNCERTAIN"
    assert parse_verdict("**B**") == "B"
    assert parse_verdict("I think B is better.") is None
