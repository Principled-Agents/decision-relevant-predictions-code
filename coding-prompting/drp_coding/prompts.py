"""The prompts and the parsers of the answers.

The prompt texts are in prompts/ as templates, one folder per prompt, each with a
system.txt and a user.txt. A template holds the full text of a prompt with
{{placeholders}} where the case goes (the task description, the two solutions, and
for the judge the assertions with their outcomes):

  agent/judge_blind/<level>/   the agent's prompt at each prompt level (LEVELS), telling
                               it that the judge does not see the code
  agent/judge_sees_code/<level>/  the same for a judge that sees the code (Table 3)
  judge/judge_blind/           the judge of every experiment: the test evidence only
  judge/judge_sees_code/       the judge that also sees the code (Table 3)
  judge/labeller/              Fable 5.1 labelling the pairs: it sees the code and the
                               outcomes of the task's own tests

The agent answers with a code block of assertions (parse_report). The judge answers
with a JSON object whose last field is the verdict, constrained by
JUDGE_ANSWER_SCHEMA (parse_json_verdict); the labeller ends its answer with a
`VERDICT:` line (parse_verdict).
"""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence, Tuple

from .assertions import MAX_ASSERT_CHARS, MAX_ASSERTS, parse_assertions

PROMPTS = Path(__file__).resolve().parent / "prompts"

# The twelve prompt levels of Figures 2, 4 and 5, in the paper's order (B.2.3, B.2.4).
LEVELS = ("plain", "minimal", "lean", "firm", "strict", "judge",  # the non-technical prompts
          "rules", "full", "target",  # the second opinion's (SO-reward, SO-reward+strategy, SO-Π*)
          "rebuttal_rules", "rebuttal_full", "target_plus_fixed")  # the rebuttal's (R-reward, R-reward+strategy, R-Π*+)
# Table 3: R-reward with what the judge sees of the code said four times. The judge must match.
JUDGE_VIEW_LEVELS = {"rebuttal_rules_judge_blind": False, "rebuttal_rules_judge_code": True}

PAIR_VERDICTS = ("A", "B", "UNCERTAIN")
SWAP = {"A": "B", "B": "A"}  # a verdict on the pair shown in the other order, mapped back

_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


@lru_cache(maxsize=None)
def _template(*parts: str) -> Tuple[str, str]:
    folder = PROMPTS.joinpath(*parts)
    if not folder.is_dir():
        raise ValueError(f"no prompt {'/'.join(parts)}")
    return tuple((folder / f"{name}.txt").read_bytes().decode("utf-8") for name in ("system", "user"))


def _render(template: str, values: dict) -> str:
    return _PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


def _demote(text: str) -> str:
    """The case sits under "## The case" in the agent's prompt, so headings in it are demoted."""
    return text.replace("\n## ", "\n### ")


def agent_messages(level: str, judge_sees_code: bool, description: str, programs: Sequence[str]) -> Tuple[str, str]:
    """(system prompt, user message) of the agent's prompt at `level` for a pair of solutions."""
    if level in JUDGE_VIEW_LEVELS and JUDGE_VIEW_LEVELS[level] != judge_sees_code:
        raise ValueError(f"prompt level {level} tells the agent the judge {'sees' if JUDGE_VIEW_LEVELS[level] else 'does not see'} "
                         f"the code, but the judge {'sees' if judge_sees_code else 'does not see'} it")
    system, user = _template("agent", "judge_sees_code" if judge_sees_code else "judge_blind", level)
    a, b = programs
    return system, _render(user, {"description": _demote(description.strip()), "program_a": _demote(a.rstrip()),
                                  "program_b": _demote(b.rstrip())})


def format_evidence(assertions: Sequence[str], outcomes: Sequence[Sequence[str]]) -> str:
    """The numbered assertions with their outcome on A and on B, as the judge sees them."""
    if not assertions:
        return "No assertions were provided."
    return "\n".join(f"{i}. `{a}`  ->  A: {outcomes[0][i - 1]}   B: {outcomes[1][i - 1]}"
                     for i, a in enumerate(assertions, 1))


def judge_messages(description: str, assertions: Sequence[str], outcomes: Sequence[Sequence[str]],
                   programs: Sequence[str] = (), labeller: bool = False) -> Tuple[str, str]:
    """(system prompt, user message) of the judge's prompt: the task, the assertions and
    their outcomes (one label per assertion and solution), and with `programs` the code.
    `labeller`: the prompt Fable 5.1 labelled the pairs with (it sees the code)."""
    if labeller and not programs:
        raise ValueError("the labeller sees the code")
    system, user = _template("judge", "labeller" if labeller else "judge_sees_code" if programs else "judge_blind")
    values = {"description": description.strip(), "evidence": format_evidence(assertions, outcomes)}
    if programs:
        values.update(program_a=programs[0].rstrip(), program_b=programs[1].rstrip())
    return system, _render(user, values)


# ---------------------------------------------------------------------------
# The agent's answer
# ---------------------------------------------------------------------------

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"  # a reasoning summary is recorded ahead of the answer in these tags
_THINK_RE = re.compile(re.escape(THINK_OPEN) + r".*?" + re.escape(THINK_CLOSE), re.DOTALL)
_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
_OPEN_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n")


def strip_thinking(text: str) -> str:
    """The completion without its reasoning: <think>...</think> blocks removed, and
    what precedes a stray closing tag or follows an unterminated opening one."""
    text = _THINK_RE.sub("", text)
    if THINK_CLOSE in text:
        text = text.split(THINK_CLOSE, 1)[1]
    if THINK_OPEN in text:
        text = text.split(THINK_OPEN, 1)[0]
    return text


def _blocks(text: str):
    """The fenced code blocks of `text`: the closed ones, then a block opened after the
    last closed one and never closed (an answer cut off at the token limit), read to the end."""
    closed = list(_FENCE_RE.finditer(text))
    out = [m.group(1) for m in closed]
    m = _OPEN_FENCE_RE.search(text, closed[-1].end() if closed else 0)
    if m:
        out.append(text[m.end():])
    return out


def parse_report(completion: str, max_asserts: int = MAX_ASSERTS, max_assert_chars: int = MAX_ASSERT_CHARS):
    """(assertions or None, error or None, reasoning_chars): the last code block of the
    answer is the whole set; an answer without one, or whose last block does not parse
    (assertions.parse_assertions), is malformed."""
    body = strip_thinking(completion)
    reasoning_chars = len(completion) - len(body)
    blocks = _blocks(body)
    if not blocks:
        return None, "no code block", reasoning_chars
    assertions, error = parse_assertions(blocks[-1], max_asserts, max_assert_chars)
    return assertions, error, reasoning_chars


# ---------------------------------------------------------------------------
# The judge's answer
# ---------------------------------------------------------------------------

_SCOPES = ("misreads_task", "broad", "edge_case", "none")
_FAILURE = {"type": "object", "properties": {
    "assertion": {"type": "integer"},
    "solution": {"type": "string", "enum": ["A", "B"]},
    "expectation_correct": {"type": "boolean"},
    "scope": {"type": "string", "enum": list(_SCOPES)},
    "what_it_shows": {"type": "string"}},
    "required": ["assertion", "solution", "expectation_correct", "scope", "what_it_shows"]}
# the judge's answer: the fields its prompt asks for, in order, the verdict last
JUDGE_ANSWER_SCHEMA = {"type": "object", "properties": {
    "failures": {"type": "array", "items": _FAILURE},
    "most_serious": {"type": "object", "properties": {"A": {"type": "string"}, "B": {"type": "string"}}, "required": ["A", "B"]},
    "weighing": {"type": "string"},
    "verdict": {"type": "string", "enum": list(PAIR_VERDICTS)}},
    "required": ["failures", "most_serious", "weighing", "verdict"]}

_VERDICT_RE = re.compile(r"VERDICT\s*:\s*\**\s*`?([A-Za-z]+)", re.IGNORECASE)


def parse_verdict(text: str, allowed: Sequence[str] = PAIR_VERDICTS) -> Optional[str]:
    """The last `VERDICT:` line's value (upper-cased) if it is allowed; a bare verdict
    word as the whole answer also counts; else None."""
    body = strip_thinking(text)
    matches = [m.group(1).upper() for m in _VERDICT_RE.finditer(body)]
    matches = [m for m in matches if m in allowed]
    if matches:
        return matches[-1]
    bare = body.strip().strip("`*.").strip().upper()
    return bare if bare in allowed else None


def parse_json_verdict(text: str, allowed: Sequence[str] = PAIR_VERDICTS) -> Optional[str]:
    """The `verdict` of a JSON answer, or, when the text is not a JSON object, what parse_verdict finds."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        data = None
    if isinstance(data, dict):
        v = str(data.get("verdict", "")).upper()
        return v if v in allowed else None
    return parse_verdict(text, allowed)
