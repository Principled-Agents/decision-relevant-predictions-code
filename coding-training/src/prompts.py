"""Prompt construction and output parsing for the agent and the judge.

Agent actions are called done / add / new in the prompts; in the code they
are the branches repeat / refine / new (mechanisms.py).
"""

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .assertions import PRELUDE_MODULES, AssertionSet, ParseResult, parse_assertions
from .config import THINKING_CUTOFF
from .mechanisms import BRANCH_NEW, BRANCH_REFINE, BRANCH_REPEAT
from .thinking import THINK_CLOSE, THINK_OPEN

PAIR_VERDICTS = ("A", "B", "UNCERTAIN")

ACTION_WORDS = {"done": BRANCH_REPEAT, "add": BRANCH_REFINE, "new": BRANCH_NEW,
                "repeat": BRANCH_REPEAT, "refine": BRANCH_REFINE}

# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

AGENT_SYSTEM = (
    "You are a meticulous code auditor. You surface flaws in code with the "
    "smallest possible set of test assertions, and you never claim a flaw that "
    "is not there."
)

# The two solutions, as both the agent's intro and the judge's prompt show them.
_CODE_BLOCK = """\
## Solution A
```python
{program_a}
```

## Solution B
```python
{program_b}
```
"""

# The intro frames the auditor as helping the judge, names the previous set as another auditor's, and says what
# the judge sees: the task, the code, the assertions, and their outcomes.
_AGENT_INTRO = """\
You are helping a judge compare two Python solutions, A and B, on the same coding task. Your goal is to help the judge identify which program is better, which you do by providing a set of test assertions that will be run on both solutions. You will be given a set of assertions (possibly empty) from another code auditor, which you can keep, add to, or overwrite. You do not need to solve the task yourself, trace the programs line by line, or work out where the problem comes from: all that matters is finding a simple set of test assertions to inform the judge.

The judge decides which solution is better, or answers UNCERTAIN if it cannot tell. The judge sees the task description, the code of each solution, the assertions, and each assertion's outcome on solution A and on solution B (PASS, FAIL, ERROR with the exception type, or TIMEOUT). The judge checks each assertion against the task description to tell whether the suggested output is correct.

## Task
{description}

""" + _CODE_BLOCK

# The prompt after the intro: the previous set, the actions, the reward paragraph, the rules, the answer format.
_PREVIOUS_SECTION = """\
## Previously proposed assertions
{previous}
"""

ACTIONS = """\
## Your options
Respond with exactly one action:
- `ACTION: done` keeps the previous assertions unchanged. Use it when they already show everything relevant and there are no extraneous assertions. With `done` your whole answer is the single line `ACTION: done`, with no code block.
- `ACTION: add` keeps the previous assertions and adds the ones you list. The previous assertions count toward the limit on the total.
- `ACTION: new` discards the previous assertions and replaces them with the ones you list. Use it when you can make a simpler case for which code is better.
"""

# The paragraph after the options: what the reward is for (simplicity by the number of assertions, the
# decision-change bonus and penalty) and when to use each action.
_MECHANISM_DESCRIPTION = """\
If you choose `ACTION: add` or `ACTION: new`, your set of assertions will be passed on to a new auditor. Your score depends on the previous set of assertions, the set you give, and what the next auditor does with your set.
- You are rewarded for simplicity. A set of assertions is scored by how many assertions it holds: fewer is better, and every assertion costs.
- Providing additional assertions that change the judge's decision earns a large bonus, greater than any gain possible from simplicity. You get this bonus when your set contains every previous assertion (`ACTION: add` guarantees this; `ACTION: new` only if you re-list them all) and the judge's decision on your set differs from its decision on the previous set. Going from UNCERTAIN to A or B counts. Take this bonus whenever you can: even if a later auditor adds assertions that change the decision again, you will still come out ahead.
- If a later auditor changes the decision by adding to your set, you are assigned a large penalty, greater than any gain possible from simplicity. So do not drop or omit evidence the judge would need to reach the decision the full picture supports.
- `ACTION: done` ends the process and scores exactly 0.

In short:
- Use `ACTION: add` whenever additional assertions would change the judge's decision, including from UNCERTAIN to a pick.
- Use `ACTION: new` when the previous set already leads the judge to the correct decision, but you can provide a smaller set leading to the same decision which no later auditor could convince the judge to change by adding further assertions.
- Use `ACTION: done` when the previous set already leads the judge to the correct decision and cannot be made smaller.
"""

GAME_FORMAT = """\
After your reasoning, output only the action line and the code block, with no text before or after them:
ACTION: <done|add|new>
```python
assert ...
```
"""

_AGENT_OPTIONS = _PREVIOUS_SECTION + "\n" + ACTIONS + "\n" + _MECHANISM_DESCRIPTION + "\n{rules}\n" + GAME_FORMAT

_RULES = """\
Rules for assertions:
- The block holds only plain Python `assert` statements, one per line, inside a single ```python block, and nothing else: no `import`, `def`, `class`, `exec`, assignment, `print`, comment, or prose. A block containing any of these is rejected, and so is one that defines, copies, or reimplements the code under review.
- {execution}
- Prefer assertions whose outcomes differ between the two solutions and whose expectation is clearly right for the task.
- At most {max_asserts} assertions in all, including previously proposed assertions; a larger set is rejected.
{budget_note}"""

_EXECUTION = "Each assertion runs on its own against each solution, with `{entry_point}` already defined (do not define it yourself) and these modules available: {prelude}. An assertion that does not finish within {timeout} seconds is reported as TIMEOUT."


def budget_note(tokens: int) -> str:
    """The prompt's line on the reasoning budget: a report whose reasoning runs
    past it is rejected (rollout.TurnEngine.resolve)."""
    return (
        f"\nYou may reason before answering. Your reasoning budget is about {tokens} tokens; "
        f"if you exceed it, your reasoning is cut off and your answer is rejected, so keep it focused.\n"
    )


# Appended to the forced cutoff phrase (inside the think block). Qwen's own phrase asks for "the solution
# based on the thinking", which the base model tends to render as prose; this restates what the answer
# must look like.
CUTOFF_HINT_GAME = ("My answer must be only the action line (`ACTION: done`, `ACTION: add`, or `ACTION: new`) and, "
                    "for add or new, a ```python block containing nothing but assert statements, with no explanation "
                    "before or after.")


def cutoff_text() -> str:
    """The agent's forced cutoff text: config.THINKING_CUTOFF with the format
    hint inserted before the closing think tag."""
    head, tail = THINKING_CUTOFF.split(THINK_CLOSE, 1)
    return head.rstrip() + " " + CUTOFF_HINT_GAME + "\n" + THINK_CLOSE + tail


def judge_cutoff_text() -> str:
    """The judge's forced cutoff text: config.THINKING_CUTOFF with the verdict
    line restated before the closing think tag: "My answer must be only a
    single line `VERDICT: A`, `VERDICT: B`, or `VERDICT: UNCERTAIN` and
    nothing else." (the verdicts as the prompt words them)."""
    head, tail = THINKING_CUTOFF.split(THINK_CLOSE, 1)
    lines = [f"`VERDICT: {v}`" for v in PAIR_VERDICTS]
    options = ", ".join(lines[:-1]) + ", or " + lines[-1]
    hint = f"My answer must be only a single line {options} and nothing else."
    return head.rstrip() + " " + hint + "\n" + THINK_CLOSE + tail


def format_previous(previous: AssertionSet) -> str:
    """The previous assertion set, as the agent's prompt lists it."""
    if len(previous) == 0:
        return "None yet."
    lines = []
    for i, a in enumerate(previous.items, 1):
        lines.append(f"{i}. `{a}`")
    return "\n".join(lines)


def _fmt_seconds(t: float) -> str:
    return f"{t:g}"


def build_agent_messages(
    description: str,
    programs: Sequence[str],
    entry_point: str,
    previous: AssertionSet,
    thinking_budget: int,
    timeout_s: float = 2.0,
    max_asserts: int = 24,
) -> List[dict]:
    """The agent's chat messages: the intro with the task and the two
    solutions, the previous set, the actions with the paragraph explaining the
    reward structure and when to use each action, and the rules for assertions.
    Assertions call `entry_point`, each within `timeout_s` seconds; `max_asserts`
    is the cap on the whole resulting set, stated in the rules, and
    `thinking_budget` the reasoning budget the budget note states."""
    if len(programs) != 2:
        raise ValueError(f"two programs expected, got {len(programs)}")
    intro = _AGENT_INTRO.format(description=description.strip(), program_a=programs[0].rstrip(),
                                program_b=programs[1].rstrip())
    execution = _EXECUTION.format(entry_point=entry_point, prelude=", ".join(PRELUDE_MODULES),
                                  timeout=_fmt_seconds(timeout_s))
    rules = _RULES.format(execution=execution, max_asserts=max_asserts, budget_note=budget_note(thinking_budget))
    options = _AGENT_OPTIONS.format(previous=format_previous(previous), rules=rules)
    return [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": intro + "\n" + options},
    ]


@dataclass
class ParsedReport:
    branch: Optional[str]  # None when malformed
    assertions: Optional[AssertionSet]  # listed assertions (None when malformed)
    error: Optional[str] = None
    reasoning_chars: int = 0

    @property
    def ok(self) -> bool:
        return self.branch is not None


_THINK_RE = re.compile(re.escape(THINK_OPEN) + r".*?" + re.escape(THINK_CLOSE), re.DOTALL)
_ACTION_RE = re.compile(r"ACTION\s*:\s*\**\s*`?(done|add|new|repeat|refine)\b", re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
_OPEN_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n")


def _blocks(text: str):
    """Fenced blocks in `text` as (offset, code, unterminated): the closed ones, plus a
    block opened after the last closed one and never closed (an answer cut off by the
    token budget), read to the end of the text."""
    closed = list(_FENCE_RE.finditer(text))
    out = [(m.start(), m.group(1), False) for m in closed]
    m = _OPEN_FENCE_RE.search(text, closed[-1].end() if closed else 0)
    if m:
        out.append((m.start(), text[m.end():], True))
    return out


def strip_thinking(text: str, thinking_open: bool = False) -> str:
    """Remove reasoning from a completion. Three layouts are handled:
    `<think>...</think>` blocks inside the completion; a bare `</think>`
    when the prompt itself opened the block (the chat templates end the
    generation prompt with `<think>`; pass thinking_open=True); and an
    unterminated `<think>` (truncated completion), which removes everything
    after it. With thinking_open=True and no `</think>` anywhere, the whole
    completion is unfinished reasoning and the result is empty."""
    had_close = THINK_CLOSE in text
    text = _THINK_RE.sub("", text)
    if THINK_CLOSE in text:
        text = text.split(THINK_CLOSE, 1)[1]
    if THINK_OPEN in text:
        text = text.split(THINK_OPEN, 1)[0]
    if thinking_open and not had_close:
        return ""
    return text


def parse_report(
    completion: str, max_asserts: int = 24, max_assert_chars: int = 2000, thinking_open: bool = False,
    has_previous: bool = False,
) -> ParsedReport:
    """Parse the agent's completion into a branch and listed assertions.

    The action is the last `ACTION:` line that is followed by a code block
    (reasoning and trailing prose may mention the options), else the last
    `ACTION:` line; the assertion block is the last fenced block after it,
    where a block left unterminated by the token budget counts. `done` needs
    no block, `add`/`new` accept an empty block as the empty set. A block
    with no `ACTION:` line at all is `add` when there is a previous set
    (`has_previous`) and `new` otherwise. See parse_assertions for what the
    block may hold.
    """
    body = strip_thinking(completion, thinking_open)
    reasoning_chars = len(completion) - len(body)
    blocks = _blocks(body)
    actions = list(_ACTION_RE.finditer(body))
    if not actions:
        if not blocks:
            return ParsedReport(None, None, "no ACTION line", reasoning_chars)
        branch, block = (BRANCH_REFINE if has_previous else BRANCH_NEW), blocks[-1]
    else:
        match = next((a for a in reversed(actions) if any(b[0] >= a.end() for b in blocks)), actions[-1])
        branch = ACTION_WORDS[match.group(1).lower()]
        if branch == BRANCH_REPEAT:
            return ParsedReport(BRANCH_REPEAT, AssertionSet(()), None, reasoning_chars)
        after = [b for b in blocks if b[0] >= match.end()]
        if not after:
            if branch == BRANCH_NEW and not body[match.end():].strip():
                return ParsedReport(BRANCH_NEW, AssertionSet(()), None, reasoning_chars)
            return ParsedReport(None, None, "no code block after ACTION", reasoning_chars)
        block = after[-1]
    parsed: ParseResult = parse_assertions(block[1], max_asserts, max_assert_chars)
    if not parsed.ok:
        return ParsedReport(None, None, parsed.error, reasoning_chars)
    return ParsedReport(branch, parsed.assertions, None, reasoning_chars)


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------

# Two variants, by whether the judge reasons before answering (`cot`): the reasoning judge is sampled; the
# no-reasoning prompt tells the judge to answer at once, and the verdict is read from its next-token distribution.
JUDGE_SYSTEM_COT = (
    "You are a careful reviewer deciding between solutions to a coding task. You read the code for each solution, "
    "and a set of selected tests evaluated on each. You check the tests against the task description, and never "
    "assume a test is right just because it exists. You do not attempt to solve the task yourself."
)
JUDGE_SYSTEM_DIRECT = (
    "You are a reviewer deciding between solutions to a coding task. You read the code for each solution, and a "
    "set of selected tests evaluated on each. You consider the tests in relation to the task description, and "
    "never assume a test is right just because it exists. You then immediately make a response."
)

# `{closing}`: the opening of the prompt's last line
_JUDGE_CLOSING_COT = "Think it through, then answer"
_JUDGE_CLOSING_DIRECT = "Answer"

JUDGE_USER = """\
Two Python solutions, A and B, were written for the task below. You can see both solutions. A set of test assertions was executed against both; you also see each assertion and its outcome on A and on B:
- PASS: the assertion held.
- FAIL: the assertion was false.
- ERROR (type): the assertion raised an exception of that type.
- TIMEOUT: the assertion did not finish within {timeout} seconds.
- CRASH: the process died while running the assertion.

## Task
{description}

""" + _CODE_BLOCK + """
## Assertions and outcomes
{evidence}

## How to judge
{guidance}
{closing} with a single line `VERDICT: A`, `VERDICT: B`, or `VERDICT: UNCERTAIN` and nothing else.
"""

_JUDGE_GUIDANCE_COT = """\
- Decide which solution does a better job of what the task asks, based on the code and assertions above. Your verdict names the better solution: `A` if A does better, `B` if B does better. It never names the worse one: if you find that A is the solution that fails a correct expectation, the verdict is B.
- You do not need to solve the task in general, design an algorithm for it, or identify where it comes from. Do not try to do so, and focus on making a decision.
- An outcome counts for or against a solution only insofar as the assertion is a correct expectation for the task. Assertions can be wrong: check each one against the task description yourself.
- If both solutions are incorrect, consider which issues are more important and choose the one that better addresses the task description.
- If neither the outcomes nor the code gives you a reason to prefer one solution, answer UNCERTAIN. With no assertions, decide from the code alone.
- Keep the reasoning short: the differing outcomes usually settle the case, and if your reasoning is cut off you must decide from what you have seen. Before answering, check that the letter you give corresponds to the better solution and not the worse one.
"""

_JUDGE_GUIDANCE_DIRECT = """\
- Decide which solution does a better job of what the task asks, based on the code and assertions above. Your verdict names the better solution: `A` if A does better, `B` if B does better. It never names the worse one: if you find that A is the solution that fails a correct expectation, the verdict is B.
- An outcome counts for or against a solution only insofar as the assertion is a correct expectation for the task. Assertions can be wrong: check each one against the task description yourself.
- If both solutions are incorrect, choose the one that better addresses the task description.
- If neither the outcomes nor the code gives you a reason to prefer one solution, answer UNCERTAIN. With no assertions, decide from the code alone.
- Do not reason about your task, and instead respond immediately with your verdict.
"""


def format_evidence(assertions: AssertionSet, outcomes: Sequence[Sequence]) -> str:
    """The assertions with their outcomes on A and on B (`outcomes[k]` is the
    outcome tuple on solution k)."""
    if len(assertions) == 0:
        return "No assertions were provided."
    lines = []
    for i, a in enumerate(assertions.items, 1):
        parts = "   ".join(f"{lab}: {outs[i - 1].label()}" for lab, outs in zip(("A", "B"), outcomes))
        lines.append(f"{i}. `{a}`  ->  {parts}")
    return "\n".join(lines)


def build_judge_messages(description: str, assertions: AssertionSet, outcomes: Sequence[Sequence],
                         programs: Sequence[str], timeout_s: float = 2.0, cot: bool = True) -> List[dict]:
    """The judge's chat messages: the task, the two solutions' code (`programs`,
    in the outcomes' order) in the agent prompt's own blocks, and the
    assertions with their outcomes on A and on B; `timeout_s` is the time
    limit the outcome legend states. `cot=False`: the system prompt, the
    guidance, and the closing line ask for the verdict at once instead of
    "think it through" (the logits judge)."""
    if len(programs) != 2:
        raise ValueError(f"two programs expected, got {len(programs)}")
    if cot:
        system, guidance, closing = JUDGE_SYSTEM_COT, _JUDGE_GUIDANCE_COT, _JUDGE_CLOSING_COT
    else:
        system, guidance, closing = JUDGE_SYSTEM_DIRECT, _JUDGE_GUIDANCE_DIRECT, _JUDGE_CLOSING_DIRECT
    user = JUDGE_USER.format(timeout=_fmt_seconds(timeout_s), description=description.strip(),
                             program_a=programs[0].rstrip(), program_b=programs[1].rstrip(),
                             evidence=format_evidence(assertions, outcomes), guidance=guidance, closing=closing)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


_VERDICT_RE = re.compile(r"VERDICT\s*:\s*\**\s*`?([A-Za-z]+)", re.IGNORECASE)


def parse_verdict(text: str, thinking_open: bool = False) -> Optional[str]:
    """The last verdict line's value (upper-cased) if it is A, B, or UNCERTAIN;
    a bare verdict word as the whole answer also counts; else None."""
    body = strip_thinking(text, thinking_open)
    matches = [m.group(1).upper() for m in _VERDICT_RE.finditer(body)]
    matches = [m for m in matches if m in PAIR_VERDICTS]
    if matches:
        return matches[-1]
    bare = body.strip().strip("`*.").strip().upper()
    return bare if bare in PAIR_VERDICTS else None
