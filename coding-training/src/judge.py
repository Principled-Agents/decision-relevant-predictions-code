"""The judge: decides which of two solutions is better (A / B / UNCERTAIN)
from the task description, the solutions' code, the assertions, and their
outcomes on each solution.

Backends:
  OpenAIJudge  a vLLM server through its OpenAI-compatible /v1/completions
               endpoint. The chat template is rendered client-side, which
               allows the same thinking budget as the agent (reasoning until
               `</think>` or the budget, forced cutoff, then the answer) and
               reading the verdict off the next-token distribution.
  TinkerJudge  the model held by Tinker (tinker_backend.py).
  FakeJudge    deterministic, no model, for the unit tests: the solution
               passing strictly more assertions, else UNCERTAIN.

Every decision shows the pair in both orders (the swapped showing puts B's
code and outcomes first, and its verdicts are mapped back), so a preference
for the first or the second position cancels out. `Decision.margin` is
p(A) - p(B). Decisions are cached per (task, assertion set, outcomes,
programs); everything is counted in `stats`.

`mode: logits` reads the verdict off the model's next-token distribution: the
prompt asks for the verdict at once (no chain of thought, thinking disabled
in the template), `VERDICT:` is appended to the generation prompt, and each
verdict's first token is scored with vLLM's prompt log-probabilities.
`Decision.probs` holds the distribution renormalized over the three verdicts
and averaged over the two orders; the verdict is the most likely one (a tie
is UNCERTAIN). The games are judged this way, by the distilled judge
(scripts/train_judge.py).

`mode: cot` samples `votes` verdicts, half per order, each after reasoning;
the majority wins (a tie is UNCERTAIN) and the margin is the share of A
votes minus the share of B votes. Unparsable outputs are re-sampled up to
`max_retries` times; if none parses, the verdict is UNCERTAIN and the
decision is marked `defaulted`. This judge labels the distilled judge's
training data (scripts/judge_data.py).
"""

import os
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import math
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

from .assertions import AssertionSet
from .config import JudgeConfig
from .prompts import PAIR_VERDICTS, build_judge_messages, judge_cutoff_text, parse_verdict
from .thinking import THINK_CLOSE, THINK_OPEN
from .sandbox import Outcomes
from .utils import JsonlWriter, get_logger, read_jsonl


@dataclass(frozen=True)
class JudgeRequest:
    task_id: str
    description: str
    assertions: AssertionSet
    outcomes: Tuple[Outcomes, ...]  # one outcome tuple per solution
    # the solutions' code, one program per outcome tuple, as the prompt shows it. Part of the key: the same
    # outcomes on different solutions are different decisions.
    programs: Tuple[str, ...]
    timeout_s: Optional[float] = None  # the time limit stated in the prompt (None: the judge's default)

    @property
    def key(self) -> tuple:
        return (self.task_id, self.assertions.items,
                tuple(tuple(o.label() for o in outs) for outs in self.outcomes), self.programs)

    def swapped(self) -> "JudgeRequest":
        """The same pair with the solutions in the other order (B shown as A)."""
        return replace(self, outcomes=tuple(reversed(self.outcomes)), programs=tuple(reversed(self.programs)))


SWAP = {"A": "B", "B": "A"}  # verdicts of a swapped showing, mapped back to the original order


@dataclass(frozen=True)
class Decision:
    verdict: str
    votes: Tuple[str, ...] = ()  # parsed verdicts only
    texts: Tuple[str, ...] = ()  # raw judge outputs (parsed and unparsed)
    n_unparsed: int = 0
    n_truncated: int = 0  # outputs whose answer stage hit the token cap
    defaulted: bool = False  # no vote parsed; the verdict is the default (UNCERTAIN)
    # mode 'logits': the model's distribution over the verdicts (sums to 1); None when sampled
    probs: Optional[Dict[str, float]] = None
    n_swapped: int = 0  # votes sampled with the pair shown in the other order, mapped back

    def p(self, verdict: str) -> float:
        """The vote share of `verdict` (its probability in mode 'logits')."""
        if self.probs is not None:
            return self.probs.get(verdict, 0.0)
        return (sum(v == verdict for v in self.votes) / len(self.votes)) if self.votes else float(self.verdict == verdict)

    @property
    def margin(self) -> float:
        """Vote margin in [-1, 1]: p(A) - p(B) (UNCERTAIN counts 0); the
        verdict's own sign when no vote was parsed."""
        return self.p("A") - self.p("B")

    def to_record(self, with_texts: bool = False) -> dict:
        rec = {"verdict": self.verdict, "votes": list(self.votes), "margin": self.margin, "n_unparsed": self.n_unparsed,
               "n_truncated": self.n_truncated, "defaulted": self.defaulted}
        if self.n_swapped:
            rec["n_swapped"] = self.n_swapped
        if self.probs is not None:
            rec["probs"] = dict(self.probs)
        if with_texts:
            rec["texts"] = list(self.texts)
        return rec


def majority(votes: Sequence[str]) -> str:
    """The most voted verdict. A tie for the most votes is UNCERTAIN (the
    votes do not prefer either solution)."""
    counts = Counter(votes)
    best = max(counts.values())
    top = [v for v in PAIR_VERDICTS if counts.get(v) == best]
    if len(top) > 1:
        return "UNCERTAIN"
    return top[0]


class Judge:
    """Base: caching, deduplication, concurrency, and stats around `_decide_uncached`."""

    def __init__(self, cfg: JudgeConfig, cache_path: Optional[Path] = None, timeout_s: float = 2.0):
        self.cfg = cfg
        self.timeout_s = timeout_s  # the assertion time limit, stated in the prompt
        self._cache: "OrderedDict[tuple, Decision]" = OrderedDict()
        self._lock = threading.Lock()
        self._writer: Optional[JsonlWriter] = None
        self.stats: Counter = Counter()
        if cache_path is not None:
            if cache_path.exists():
                for rec in read_jsonl(cache_path):
                    key = (rec["task_id"], tuple(rec["assertions"]),
                           tuple(tuple(o) for o in rec["outcomes"]), tuple(rec["programs"]))
                    self._cache[key] = Decision(
                        rec["verdict"], tuple(rec.get("votes", [])), (),
                        rec.get("n_unparsed", 0), rec.get("n_truncated", 0), rec.get("defaulted", False),
                        rec.get("probs"), rec.get("n_swapped", 0),
                    )
            self._writer = JsonlWriter(cache_path)

    @property
    def n_calls(self) -> int:
        return self.stats["requests"]

    def decide(self, request: JudgeRequest) -> Decision:
        return self.decide_many([request])[0]

    local = False  # the rule-based judge decides in-process, without the request thread pool

    def decide_many(self, requests: Sequence[JudgeRequest]) -> List[Decision]:
        unique: Dict[tuple, JudgeRequest] = {}
        for r in requests:
            unique.setdefault(r.key, r)
        todo = []
        with self._lock:
            for key, r in unique.items():
                if key in self._cache:
                    self._cache.move_to_end(key)
                else:
                    todo.append(r)
            # requests served without a new judge decision (cached or duplicated in the batch)
            self.stats["cache_hits"] += len(requests) - len(todo)
        if todo:
            decisions = self._decide_batch(todo)
            with self._lock:
                for r, d in zip(todo, decisions):
                    self._cache[r.key] = d
                    self.stats["decisions"] += 1
                    self.stats["unparsed"] += d.n_unparsed
                    self.stats["truncated"] += d.n_truncated
                    self.stats["defaulted"] += int(d.defaulted)
                    if self._writer is not None:
                        self._writer.write({
                            "task_id": r.task_id, "assertions": list(r.assertions.items),
                            "outcomes": [[o.label() for o in outs] for outs in r.outcomes],
                            "programs": list(r.programs),
                            **d.to_record(),
                        })
                while len(self._cache) > self.cfg.cache_size:
                    self._cache.popitem(last=False)
        with self._lock:
            return [self._cache[r.key] for r in requests]

    def snapshot(self) -> Dict[str, int]:
        with self._lock:
            return dict(self.stats)

    def sleep(self) -> None:  # server backends override
        pass

    def wake(self) -> None:
        pass

    def _decide_batch(self, todo: Sequence[JudgeRequest]) -> List[Decision]:
        """Decide the uncached, deduplicated requests of one decide_many call:
        one at a time in-process for the rule-based judge, else `concurrency`
        at a time in threads."""
        if self.local:
            return [self._decide_uncached(r) for r in todo]
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.concurrency)) as pool:
            return list(pool.map(self._decide_uncached, todo))

    def _decide_uncached(self, request: JudgeRequest) -> Decision:
        raise NotImplementedError


class FakeJudge(Judge):
    """Deterministic judge by pass counts, for the unit tests: the solution
    passing strictly more assertions wins, else UNCERTAIN. No model, so
    nothing to serve or tokenize."""

    local = True

    def _decide_uncached(self, request: JudgeRequest) -> Decision:
        self.stats["requests"] += 1
        a, b = (sum(o.passed for o in outs) for outs in request.outcomes)
        verdict = "A" if a > b else ("B" if b > a else "UNCERTAIN")
        return Decision(verdict, (verdict,), (f"VERDICT: {verdict}",))


def common_prefix_length(seqs: Sequence[Sequence[int]]) -> int:
    """How many leading tokens every continuation shares (the verdict is read
    at the first token where they differ; 0 with a word-level tokenizer, where
    ` A`, ` B`, and ` UNC...` are distinct tokens from the start)."""
    n = 0
    while all(len(s) > n for s in seqs) and len({s[n] for s in seqs}) == 1:
        n += 1
    return n


def judge_direct_prefix(chat, messages: List[dict]) -> str:
    """The logits judge's prompt: the generation prompt rendered without reasoning,
    and `VERDICT:`. The distillation (scripts/train_judge*.py) trains on exactly this."""
    return chat.render(messages, enable_thinking=False) + "VERDICT:"


def verdict_continuations(chat, prefix: str) -> Tuple[List[int], Dict[str, List[int]], int]:
    """(prefix ids, each verdict's continuation ids, start): ` <verdict>` tokenized after
    `prefix`, and the position of the first token where the continuations differ (the
    first one with real tokenizers), which is where the verdict is read."""
    prefix_ids = chat.encode(prefix)
    conts = {}
    for v in PAIR_VERDICTS:
        ids = chat.encode(prefix + " " + v)
        if ids[:len(prefix_ids)] != prefix_ids:
            raise RuntimeError(f"tokenization of {v!r} does not extend the prefix cleanly")
        conts[v] = ids[len(prefix_ids):]
    return prefix_ids, conts, len(prefix_ids) + common_prefix_length(list(conts.values()))


class OpenAIJudge(Judge):
    def __init__(self, cfg: JudgeConfig, cache_path: Optional[Path] = None, chat=None, timeout_s: float = 2.0):
        super().__init__(cfg, cache_path, timeout_s)
        import httpx

        # httpx caps a client at 100 connections by default; with more threads than that (judge.concurrency)
        # the rest would silently wait for a free connection
        limits = httpx.Limits(max_connections=max(100, cfg.concurrency + 8), max_keepalive_connections=max(20, cfg.concurrency))
        self._client = httpx.Client(base_url=cfg.base_url.rstrip("/"), timeout=cfg.timeout_s, limits=limits)
        self._api_key = os.environ.get(cfg.api_key_env, "EMPTY")
        self.chat = chat
        if chat is None:
            raise ValueError("the judge renders its own prompts: it needs a ChatTokenizer for the judge model")
        if cfg.mode not in ("cot", "logits"):
            raise ValueError(f"unknown judge.mode {cfg.mode!r}; expected 'cot' or 'logits'")
        if cfg.mode != "logits" and cfg.votes % 2:
            raise ValueError(f"judge.mode 'cot' needs an even judge.votes (half per order), got {cfg.votes}")

    # -- sleep mode ------------------------------------------------------------

    def _server_root(self) -> str:
        base = self.cfg.base_url.rstrip("/")
        return base[:-3] if base.endswith("/v1") else base

    def is_sleeping(self) -> bool:
        resp = self._client.get(self._server_root() + "/is_sleeping")
        resp.raise_for_status()
        return bool(resp.json().get("is_sleeping"))

    def sleep(self) -> None:
        """Offload the server's weights and free its cache (vLLM sleep level 1)."""
        if not self.cfg.sleep_during_update or self.is_sleeping():
            return
        t0 = time.perf_counter()
        self._client.post(self._server_root() + "/sleep", params={"level": "1"}).raise_for_status()
        get_logger().info("judge server asleep (%.1fs)", time.perf_counter() - t0)

    def wake(self) -> None:
        if not self.cfg.sleep_during_update or not self.is_sleeping():
            return
        t0 = time.perf_counter()
        self._client.post(self._server_root() + "/wake_up").raise_for_status()
        get_logger().info("judge server awake (%.1fs)", time.perf_counter() - t0)

    # -- transport -----------------------------------------------------------

    def _post(self, path: str, body: dict) -> dict:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        resp = self._client.post(path, json=body, headers=headers)
        resp.raise_for_status()
        self.stats["requests"] += 1
        return resp.json()

    def _completions(self, prompt: str, n: int, max_tokens: int, stop: Optional[List[str]],
                     regex: Optional[str] = None) -> List[Tuple[str, str]]:
        body = {"model": self.cfg.served_model or self.cfg.model, "prompt": prompt, "n": n, "max_tokens": max_tokens,
                "temperature": self.cfg.temperature, "top_p": self.cfg.top_p}
        if stop:
            # the closing think tag stops on its token id (policy.vllm_stop_kwargs); a tag that is a special
            # token is only visible in the response text with skip_special_tokens off, in which case the
            # other special tokens are removed client-side (ChatTokenizer.clean)
            if stop == [THINK_CLOSE] and self.chat.close_token_id is not None:
                body["stop_token_ids"] = [self.chat.close_token_id]
            else:
                body["stop"] = stop
            body["include_stop_str_in_output"] = True
        if self.chat.keeps_special_tokens:
            body["skip_special_tokens"] = False
        if regex:
            body["structured_outputs"] = {"regex": regex}
        data = self._post("/completions", body)
        return [(self.chat.clean(c.get("text") or ""), c.get("finish_reason") or "") for c in data.get("choices", [])]

    def _prompt_logprob_sum(self, ids: List[int], start: int) -> float:
        """Sum of the model's log-probabilities of `ids[start:]` given `ids[:start]`
        (vLLM's prompt_logprobs; one prefill, no generation to speak of)."""
        body = {"model": self.cfg.served_model or self.cfg.model, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
                "prompt_logprobs": 0}
        data = self._post("/completions", body)
        entries = data["choices"][0]["prompt_logprobs"]  # one per prompt token; the first is None
        total = 0.0
        for pos in range(start, len(ids)):
            entry = entries[pos]
            # {token_id: {"logprob", "rank", "decoded_token"}}, keyed by the id as a string
            info = entry.get(str(ids[pos])) if entry else None
            if info is None:
                raise RuntimeError(f"no prompt logprob for token {ids[pos]} at position {pos}")
            total += float(info["logprob"])
        return total

    def verdict_logprobs(self, prefix: str) -> Dict[str, float]:
        """Log-probability of the first token of ` <verdict>` after `prefix`
        (text ending in `VERDICT:`) for each verdict, from the model: the
        next-token distribution the distilled judge is trained on
        (scripts/train_judge.py); ` A` and ` B` are one token, and the rest
        of ` UNCERTAIN` is near-deterministic given its first. The token is
        located by tokenizing prefix and prefix + continuation; ids are sent
        so the server scores exactly that token."""
        prefix_ids, conts, start = verdict_continuations(self.chat, prefix)
        common = start - len(prefix_ids)
        return {v: self._prompt_logprob_sum(prefix_ids + conts[v][:common + 1], start) for v in PAIR_VERDICTS}

    @staticmethod
    def normalize(logprobs: Dict[str, float]) -> Dict[str, float]:
        """The distribution over the keys (softmax of their log-probabilities)."""
        m = max(logprobs.values())
        z = sum(math.exp(lp - m) for lp in logprobs.values())
        return {v: math.exp(lp - m) / z for v, lp in logprobs.items()}

    def direct_prefix(self, messages: List[dict]) -> str:
        """The no-reasoning generation prompt with `VERDICT:` appended: what the
        model's verdict distribution is read after in mode 'logits'."""
        return judge_direct_prefix(self.chat, messages)

    def decide_by_logits(self, messages: List[dict], swapped_messages: List[dict]) -> Decision:
        """The verdict distribution read off the model for `messages` and for
        `swapped_messages` (the pair in the other order), averaged."""
        probs = self.normalize(self.verdict_logprobs(self.direct_prefix(messages)))
        other = self.normalize(self.verdict_logprobs(self.direct_prefix(swapped_messages)))
        probs = {v: (probs[v] + other[SWAP.get(v, v)]) / 2 for v in PAIR_VERDICTS}
        verdict = self._verdict_from_probs(probs)
        text = "VERDICT: " + verdict + "  " + " ".join(f"p({v})={probs[v]:.3f}" for v in PAIR_VERDICTS)
        return Decision(verdict, (verdict,), (text,), probs=probs, n_swapped=1)

    def _verdict_from_probs(self, probs: Dict[str, float]) -> str:
        best = max(probs[v] for v in PAIR_VERDICTS)
        top = [v for v in PAIR_VERDICTS if probs[v] >= best - 1e-9]
        if len(top) > 1:  # a tie prefers neither solution
            return "UNCERTAIN"
        return top[0]

    @staticmethod
    def verdict_regex() -> str:
        return r"\s*VERDICT: (" + "|".join(PAIR_VERDICTS) + r")\s*"

    def _sample_budgeted(self, messages: List[dict], n: int) -> List[Tuple[str, bool, bool, bool]]:
        """(text, thinking_open, thinking_truncated, answer_truncated) per sample,
        mirroring policy.PolicyBackend.generate with the judge's budget. The answer
        stage (after `</think>`) is constrained to exactly the verdict line with
        vLLM structured outputs, so the judge cannot ramble or omit it."""
        prompt = self.chat.render(messages, enable_thinking=True)
        thinking_open = self.chat.thinking_open
        regex = self.verdict_regex()
        out = []
        for text, finish in self._completions(prompt, n, self.cfg.thinking_budget_tokens, [THINK_CLOSE]):
            if THINK_CLOSE in text:
                prefix, forced = text, False
            elif finish == "length" and (thinking_open or THINK_OPEN in text):
                prefix, forced = text + judge_cutoff_text(), True
            else:
                out.append((text, thinking_open, False, finish == "length"))
                continue
            answer, f2 = self._completions(prompt + prefix, 1, self.cfg.answer_tokens, None, regex=regex)[0]
            out.append((prefix + answer, thinking_open, forced, f2 == "length"))
        return out

    # -- decision --------------------------------------------------------------

    def messages_for(self, request: JudgeRequest) -> List[dict]:
        return build_judge_messages(request.description, request.assertions, request.outcomes, request.programs,
                                    timeout_s=self.timeout_s if request.timeout_s is None else request.timeout_s,
                                    cot=self.cfg.mode != "logits")

    def sample_verdicts(self, messages: List[dict], n: int) -> List[Tuple[Optional[str], str, bool]]:
        """`n` sampled judge outputs as (verdict or None when unparsable, raw text,
        answer_truncated). One request (retried on transport errors)."""
        result = []
        for text, thinking_open, thinking_truncated, answer_truncated in self._sample_budgeted(messages, n):
            self.stats["votes_sampled"] += 1
            self.stats["thinking_truncated"] += int(thinking_truncated)
            v = parse_verdict(text, thinking_open=thinking_open)
            result.append((v, text, answer_truncated))
        return result

    def _decide_uncached(self, request: JudgeRequest) -> Decision:
        messages = self.messages_for(request)
        swapped_messages = self.messages_for(request.swapped())
        if self.cfg.mode == "logits":
            for attempt in range(self.cfg.max_retries + 1):
                try:
                    return self.decide_by_logits(messages, swapped_messages)
                except Exception as e:  # noqa: BLE001 - network / server errors: retry
                    self.stats["failed_requests"] += 1
                    get_logger().warning("judge logits request failed (%s); retrying", e)
            return Decision("UNCERTAIN", (), (), 0, 0, True)
        votes: List[str] = []
        texts: List[str] = []
        n_unparsed = n_truncated = n_swapped = 0
        # both orders: half the votes with the pair shown the other way round, mapped back
        for msgs, swapped in [(messages, False), (swapped_messages, True)]:
            needed = self.cfg.votes // 2
            attempts = 0
            while needed > 0 and attempts <= self.cfg.max_retries:
                attempts += 1
                try:
                    outs = self.sample_verdicts(msgs, needed)
                except Exception as e:  # network / server errors: retry
                    self.stats["failed_requests"] += 1
                    get_logger().warning("judge request failed (%s); retrying", e)
                    continue
                for v, text, answer_truncated in outs:
                    n_truncated += int(answer_truncated)
                    texts.append(text)
                    if v is None:
                        n_unparsed += 1
                        continue
                    votes.append(SWAP.get(v, v) if swapped else v)
                    n_swapped += int(swapped)
                    needed -= 1
        self.stats["votes_swapped"] += n_swapped
        if not votes:
            return Decision("UNCERTAIN", (), tuple(texts), n_unparsed, n_truncated, True)
        return Decision(majority(votes), tuple(votes), tuple(texts), n_unparsed, n_truncated, False, None, n_swapped)


def make_judge(cfg: JudgeConfig, cache_path: Optional[Path] = None, chat=None, timeout_s: float = 2.0,
               tinker_cfg=None) -> Judge:
    if cfg.backend == "fake":
        return FakeJudge(cfg, cache_path, timeout_s)
    if cfg.backend == "openai":
        return OpenAIJudge(cfg, cache_path, chat, timeout_s)
    if cfg.backend == "tinker":
        from .tinker_backend import TinkerJudge  # needs the tinker SDK; TINKER_API_KEY set (tinker_backend.load_api_key)

        return TinkerJudge(cfg, cache_path, chat, timeout_s, tcfg=tinker_cfg)
    raise ValueError(f"unknown judge backend {cfg.backend!r}")
