"""The judge: decides which of two solutions is better from the task description, the
assertions and their outcomes on each solution, and, when it sees the code, the code.

Each decision takes two votes, one with the pair shown as given and one with it shown
the other way round (B's outcomes and code as A's); the second vote is mapped back to
the original order, so a preference for a position cancels out. The verdict is the
majority of the votes, and UNCERTAIN on a tie: two votes that disagree give UNCERTAIN.
A vote whose answer does not parse, or whose request failed, is asked again (a new
sample) up to MAX_RETRIES more times; a decision with no vote at all is UNCERTAIN
(`defaulted`).

When the judge does not see the code it is not asked when it has nothing to go on: an
empty set, or a set whose every assertion has the same outcome on A and on B, is
UNCERTAIN by rule. Decisions are cached in a file, keyed by the task, the assertions,
their outcomes, and the code shown.
"""

import json
import threading
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .llm import ModelConfig, Requester, params
from .prompts import JUDGE_ANSWER_SCHEMA, PAIR_VERDICTS, SWAP, judge_messages, parse_json_verdict, parse_verdict

VOTES = 2  # one per order
MAX_RETRIES = 2  # further rounds for the votes that did not parse


@dataclass(frozen=True)
class JudgeRequest:
    task_id: str
    description: str
    assertions: Tuple[str, ...]
    outcomes: Tuple[Tuple[str, ...], Tuple[str, ...]]  # the outcome labels on A and on B
    programs: Tuple[str, ...] = ()  # the code of A and B when the judge sees it

    @property
    def key(self) -> tuple:
        return (self.task_id, self.assertions, self.outcomes, self.programs)

    def swapped(self) -> "JudgeRequest":
        return JudgeRequest(self.task_id, self.description, self.assertions, self.outcomes[::-1], self.programs[::-1])


@dataclass(frozen=True)
class Decision:
    verdict: str
    votes: Tuple[str, ...] = ()  # the parsed votes, in the original order
    texts: Tuple[str, ...] = ()  # the judge's answers, parsed or not
    n_unparsed: int = 0
    n_truncated: int = 0  # answers that hit the token limit
    defaulted: bool = False  # no vote parsed: UNCERTAIN by default
    n_swapped: int = 0  # votes on the pair shown the other way round

    @property
    def margin(self) -> float:
        """p(A) - p(B) over the votes (UNCERTAIN counts 0); the verdict's own sign without votes."""
        def p(v):
            return sum(x == v for x in self.votes) / len(self.votes) if self.votes else float(self.verdict == v)
        return p("A") - p("B")

    def to_record(self) -> dict:
        rec = {"verdict": self.verdict, "votes": list(self.votes), "margin": self.margin, "n_unparsed": self.n_unparsed,
               "n_truncated": self.n_truncated, "defaulted": self.defaulted}
        if self.n_swapped:
            rec["n_swapped"] = self.n_swapped
        rec["texts"] = list(self.texts)
        return rec


def majority(votes: Sequence[str]) -> str:
    """The most voted verdict; a tie for the most votes is UNCERTAIN."""
    counts = Counter(votes)
    best = max(counts.values())
    top = [v for v in PAIR_VERDICTS if counts.get(v) == best]
    return "UNCERTAIN" if len(top) > 1 else top[0]


EMPTY_SET = Decision("UNCERTAIN", ("UNCERTAIN",), ("(no assertions: default verdict, judge not called)",))
SAME_OUTCOMES = Decision("UNCERTAIN", ("UNCERTAIN",),
                         ("(same outcomes on A and B for every assertion: UNCERTAIN by rule, judge not called)",))


class Judge:
    """`cfg` the model; `sees_code`: the judge is shown the code (Table 3); `labeller`: the
    prompt Fable 5.1 labelled the pairs with (it sees the code and ends with a VERDICT line)."""

    def __init__(self, cfg: ModelConfig, folder: Optional[Path] = None, sees_code: bool = False,
                 labeller: bool = False, log=print):
        self.cfg = cfg
        self.sees_code = sees_code or labeller
        self.labeller = labeller
        self.requester = Requester(cfg, folder / "judge_requests.jsonl" if folder else None, log)
        self.cache_path = folder / "judge_decisions.jsonl" if folder else None
        self._cache: Dict[tuple, Decision] = {}
        if self.cache_path is not None and self.cache_path.exists():
            with self.cache_path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        key = (rec["task_id"], tuple(rec["assertions"]), tuple(tuple(o) for o in rec["outcomes"]),
                               tuple(rec.get("programs", ())))
                        self._cache[key] = Decision(rec["verdict"], tuple(rec["votes"]), tuple(rec["texts"]),
                                                    rec["n_unparsed"], rec["n_truncated"], rec["defaulted"],
                                                    rec.get("n_swapped", 0))
        self._lock = threading.Lock()
        self.stats: Counter = Counter()

    def shortcut(self, r: JudgeRequest) -> Optional[Decision]:
        if self.sees_code:
            return None
        if not r.assertions:
            self.stats["empty_shortcut"] += 1
            return EMPTY_SET
        if all(a == b for a, b in zip(*r.outcomes)):
            self.stats["tie_shortcut"] += 1
            return SAME_OUTCOMES
        return None

    def _params(self, r: JudgeRequest) -> dict:
        if self.sees_code and len(r.programs) != 2:
            raise ValueError(f"the judge sees the code but {r.task_id}'s request has none")
        system, user = judge_messages(r.description, r.assertions, r.outcomes, r.programs, labeller=self.labeller)
        return params(self.cfg, system, user, schema=None if self.labeller else JUDGE_ANSWER_SCHEMA)

    def _parse(self, text: str) -> Optional[str]:
        return parse_verdict(text) if self.labeller else parse_json_verdict(text)

    def decide_many(self, requests: Sequence[JudgeRequest]) -> List[Decision]:
        """The decision on every request: by rule, from the cache, or asked of the model (all
        the votes of every new decision at once, `concurrency` at a time)."""
        if not self.sees_code:  # the code is not shown, so it is not part of the decision either
            requests = [replace(r, programs=()) for r in requests]
        out: Dict[tuple, Decision] = {}
        todo: Dict[tuple, JudgeRequest] = {}
        for r in requests:
            if r.key in out or r.key in todo:
                continue
            rule = self.shortcut(r)
            if rule is not None:
                out[r.key] = rule
            elif r.key in self._cache:
                out[r.key] = self._cache[r.key]
            else:
                todo[r.key] = r
        for r, d in zip(todo.values(), self._decide(list(todo.values()))):
            out[r.key] = d
            self._cache[r.key] = d
            if self.cache_path is not None:
                with self.cache_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"task_id": r.task_id, "assertions": list(r.assertions),
                                        "outcomes": [list(o) for o in r.outcomes],
                                        **({"programs": list(r.programs)} if self.sees_code else {}),
                                        **d.to_record()}) + "\n")
        return [out[r.key] for r in requests]

    def _decide(self, todo: Sequence[JudgeRequest]) -> List[Decision]:
        if not todo:
            return []
        # per request, its two showings (as given, and swapped) and the votes each still needs
        shown = [((self._params(r), False), (self._params(r.swapped()), True)) for r in todo]
        needed = {(i, j): VOTES // 2 for i in range(len(todo)) for j in (0, 1)}
        next_sample = {k: 0 for k in needed}
        votes: List[List[str]] = [[] for _ in todo]
        texts: List[List[str]] = [[] for _ in todo]
        n_unparsed, n_truncated, n_swapped = [0] * len(todo), [0] * len(todo), [0] * len(todo)
        for _round in range(MAX_RETRIES + 1):
            batch, owners = [], []
            for (i, j), n in needed.items():
                for _ in range(n):
                    batch.append((shown[i][j][0], f"v{next_sample[(i, j)]}"))
                    owners.append((i, j))
                    next_sample[(i, j)] += 1
            if not batch:
                break
            for (i, j), resp in zip(owners, self.requester.complete(batch)):
                swapped = shown[i][j][1]
                self.stats["requests"] += 1
                if not resp.answered:
                    self.stats["failed_requests"] += 1
                    continue
                n_truncated[i] += int(resp.truncated)
                texts[i].append(resp.text)
                v = self._parse(resp.text)
                if v is None:
                    n_unparsed[i] += 1
                    continue
                votes[i].append(SWAP.get(v, v) if swapped else v)
                n_swapped[i] += int(swapped)
                needed[(i, j)] -= 1
            needed = {k: n for k, n in needed.items() if n > 0}
        out = []
        for i in range(len(todo)):
            self.stats["decisions"] += 1
            if not votes[i]:
                self.stats["defaulted"] += 1
                out.append(Decision("UNCERTAIN", (), tuple(texts[i]), n_unparsed[i], n_truncated[i], True))
            else:
                out.append(Decision(majority(votes[i]), tuple(votes[i]), tuple(texts[i]), n_unparsed[i],
                                    n_truncated[i], False, n_swapped[i]))
        return out

    def snapshot(self) -> dict:
        return {**self.stats, "requests_api": self.requester.snapshot()}
